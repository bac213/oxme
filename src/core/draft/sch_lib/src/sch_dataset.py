"""Dataset Builder for SchLayoutGPS (Pin-Axis, Block-Coupled, Text/Whitespace-Aware).

Builds strictly cross-EDA invariant bipartite Component-Net graphs (44-dim node_feats,
12-dim pin_side_feats, 8-rel adj) from curated clean .kicad_sch sheets with zero
repository leakage across splits.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .sch_parser import SchCompInst, SchNetInfo, SchSheetData, parse_kicad_sch_sheet
from .sch_schema import (
    NET_POLICY_TO_IDX,
    PIN_AXIS_TO_IDX,
    SCH_CAT_TO_IDX,
    SCH_GRID_MM,
    SCH_NODE_FEAT_DIM,
    SCH_NUM_RELATIONS,
    SCH_PIN_SIDE_DIM,
    is_bus_protocol_net,
    is_explicit_net_name,
)
from .status import update_status

LAB_ROOT = Path(__file__).resolve().parent.parent


def _compute_ground_truth_blocks(sheet: SchSheetData) -> Tuple[List[int], int]:
    """Compute functional block IDs from electrically-coherent frames or permutation-invariant communities."""
    comps = sheet.components
    n_c = len(comps)
    if n_c == 0:
        return [], 0

    sig_weight: Dict[Tuple[int, int], float] = defaultdict(float)
    for net in sheet.nets:
        if net.is_gnd or net.is_neg_rail or len(net.comp_indices) > 10:
            continue
        w = (5.0 if len(net.comp_indices) <= 3 else 3.0) if not net.is_power else 0.4
        cidxs = net.comp_indices
        for a_i in range(len(cidxs)):
            for b_i in range(a_i + 1, len(cidxs)):
                u, v = min(cidxs[a_i], cidxs[b_i]), max(cidxs[a_i], cidxs[b_i])
                sig_weight[(u, v)] += w

    # 1. Explicit rectangle/subsheet frames ONLY when genuinely partitioning electrical subcircuits
    all_frames = sheet.block_rects + sheet.subsheet_rects
    valid_frames: List[Tuple[float, float, float, float]] = []
    max_blk_cap = max(12, int(0.55 * n_c))
    for rx0, ry0, rx1, ry1 in all_frames:
        inside = [
            i for i, c in enumerate(comps)
            if rx0 - 2.0 <= c.x_mm <= rx1 + 2.0 and ry0 - 2.0 <= c.y_mm <= ry1 + 2.0
        ]
        if 2 <= len(inside) <= max_blk_cap:
            valid_frames.append((rx0, ry0, rx1, ry1))

    if len(valid_frames) >= 2:
        frame_ids = [-1] * n_c
        for i, c in enumerate(comps):
            best_area = 1e18
            for fi, (rx0, ry0, rx1, ry1) in enumerate(valid_frames):
                if rx0 - 2.0 <= c.x_mm <= rx1 + 2.0 and ry0 - 2.0 <= c.y_mm <= ry1 + 2.0:
                    area = (rx1 - rx0) * (ry1 - ry0)
                    if area < best_area:
                        best_area = area
                        frame_ids[i] = fi
        cov = sum(1 for f in frame_ids if f >= 0)
        in_w = sum(w for (u, v), w in sig_weight.items() if frame_ids[u] >= 0 and frame_ids[u] == frame_ids[v])
        ex_w = sum(
            w for (u, v), w in sig_weight.items() if frame_ids[u] >= 0 and frame_ids[v] >= 0 and frame_ids[u] != frame_ids[v]
        )
        if len({b for b in frame_ids if b >= 0}) >= 2 and cov >= max(4, int(0.50 * n_c)) and in_w >= ex_w * 2.5:
            # Propagate unframed neighbors cleanly via netlist weights (no spatial distance hacks!)
            for _ in range(3):
                next_ids = list(frame_ids)
                for i in range(n_c):
                    if next_ids[i] >= 0:
                        continue
                    sc_b: Dict[int, float] = defaultdict(float)
                    for (u, v), w in sig_weight.items():
                        if u == i and frame_ids[v] >= 0:
                            sc_b[frame_ids[v]] += w
                        elif v == i and frame_ids[u] >= 0:
                            sc_b[frame_ids[u]] += w
                    if sc_b:
                        next_ids[i] = max(sc_b.items(), key=lambda kv: kv[1])[0]
                frame_ids = next_ids
            # Cluster any remaining unframed components via pure topology (never dump into 1 catch-all bin!)
            base = len(valid_frames)
            par_u = list(range(n_c))

            def _find_u(x: int) -> int:
                while par_u[x] != x:
                    par_u[x] = par_u[par_u[x]]
                    x = par_u[x]
                return x

            for (u, v), w in sig_weight.items():
                if frame_ids[u] < 0 and frame_ids[v] < 0 and w >= 3.0:
                    ru, rv = _find_u(u), _find_u(v)
                    if ru != rv:
                        par_u[rv] = ru
            for i in range(n_c):
                if frame_ids[i] < 0:
                    frame_ids[i] = base + _find_u(i)
            rmap: Dict[int, int] = {}
            return [rmap.setdefault(b, len(rmap)) for b in frame_ids], 1

    # 2. Pure electrical-topological subcircuit community clustering (permutation-equivariant tiebreak)
    parent = list(range(n_c))
    sizes = [1] * n_c

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    edges: List[Tuple[float, int, int, int]] = []
    for (i, j), w in sig_weight.items():
        ic_bonus = 6.0 if (len(comps[i].pins) >= 4 or len(comps[j].pins) >= 4) else 0.0
        sc = round(w * 10.0 + ic_bonus, 3)
        if sc >= 20.0:
            deg_k = -(len(comps[i].pins) + len(comps[j].pins))
            edges.append((sc, deg_k, i, j))

    edges.sort(reverse=True)
    for sc, _, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri != rj and sizes[ri] + sizes[rj] <= 24:
            parent[rj] = ri
            sizes[ri] += sizes[rj]

    rmap: Dict[int, int] = {}
    return [rmap.setdefault(_find(i), len(rmap)) for i in range(n_c)], 0


def extract_directed_flow_dag(
    sheet: SchSheetData,
) -> Dict[str, Any]:
    """Extract a strictly G5-invariant, permutation-equivariant directed flow DAG.

    Builds:
      - Directed `driver -> net -> sink` causal edges from reliable library electrical
        pin types (`output`/`power_out`/`open_collector`/`open_emitter` -> `input`),
        multi-pin (`len(pins) >= 3`) canonical `lib_side` (`R` -> `L`), and 2-pin
        series passive bridging (NEVER using 2-pin symbol orientation -> 100% G5 safe!).
      - Tarjan SCC condensation + longest-path forward/reverse depth `l(v), r(v)`.
      - Canonical horizontal flow rank `dag_x in (0.05, 0.95)` giving identical ranks
        to isomorphic parallel channels (zero arbitrary human tie-breaking noise).
      - Harmonic rail & IC top/bottom anchor potential `dag_y in (-0.92, +0.92)`.
      - Identifiable ordered component pairs `dag_pairs_x [Kx, 2]` and `dag_pairs_y [Ky, 2]`
        where unidentifiable / isomorphic / cross-component pairs are masked out.
    """
    comps = sheet.components
    nets = sheet.nets
    n_c = len(comps)
    n_n = len(nets)
    n_tot = n_c + n_n

    flow_target = np.zeros((n_tot, 2), dtype=np.float32)
    if n_c == 0:
        return {
            "flow_target": flow_target,
            "dag_pairs_x": np.zeros((0, 2), dtype=np.int64),
            "dag_pairs_y": np.zeros((0, 2), dtype=np.int64),
            "dag_edges": [],
            "scc_ids": [],
        }

    net_by_name: Dict[str, SchNetInfo] = {n.name: n for n in nets}
    sig_adj_undir: List[Set[int]] = [set() for _ in range(n_c)]
    dir_edges_raw: Dict[Tuple[int, int], float] = {}

    def _add_dir(u: int, v: int, w: float) -> None:
        if u == v:
            return
        cur = dir_edges_raw.get((u, v), 0.0)
        if w > cur:
            dir_edges_raw[(u, v)] = w

    # 1. Extract directed signal edges from library pin electrical roles & multi-pin lib_side
    comp_sig_nets: List[List[int]] = [[] for _ in range(n_c)]
    net_drivers: List[Set[int]] = [set() for _ in range(n_n)]
    net_sinks: List[Set[int]] = [set() for _ in range(n_n)]
    net_passives: List[Set[int]] = [set() for _ in range(n_n)]

    for ni, net in enumerate(nets):
        if net.is_power or net.is_gnd or net.is_neg_rail or len(net.comp_indices) > 12:
            continue
        cidxs = net.comp_indices
        for ci in cidxs:
            if 0 <= ci < n_c:
                comp_sig_nets[ci].append(ni)
        for a_i in range(len(cidxs)):
            for b_i in range(a_i + 1, len(cidxs)):
                ca, cb = cidxs[a_i], cidxs[b_i]
                if 0 <= ca < n_c and 0 <= cb < n_c:
                    sig_adj_undir[ca].add(cb)
                    sig_adj_undir[cb].add(ca)

        drv_elec: Set[int] = set()
        snk_elec: Set[int] = set()
        drv_lib: Set[int] = set()
        snk_lib: Set[int] = set()
        conns_here: Set[int] = set()
        passives_here: Set[int] = set()

        for ci, pnum in net.pin_refs:
            if not (0 <= ci < n_c):
                continue
            c = comps[ci]
            sp = next((p for p in c.pins if p.number == pnum), None)
            if sp is None:
                continue
            et = sp.elec_type
            if et in ("output", "power_out", "open_collector", "open_emitter"):
                drv_elec.add(ci)
            elif et == "input":
                snk_elec.add(ci)
            if len(c.pins) >= 3:
                if sp.lib_side == "R" and ci not in snk_elec:
                    drv_lib.add(ci)
                elif sp.lib_side == "L" and ci not in drv_elec:
                    snk_lib.add(ci)
            elif len(c.pins) == 2:
                passives_here.add(ci)
            if c.category == "CONN":
                conns_here.add(ci)

        # Resolve per-net drivers & sinks (strong elec_type overrides lib_side)
        drv_all = drv_elec | drv_lib
        snk_all = snk_elec | snk_lib
        net_drivers[ni] = set(drv_all)
        net_sinks[ni] = set(snk_all)
        net_passives[ni] = set(passives_here)

        # Direct driver -> sink edges
        for u in drv_elec:
            for v in snk_elec:
                _add_dir(u, v, 3.0)
        for u in drv_all:
            for v in snk_all:
                if (v, u) not in dir_edges_raw:
                    _add_dir(u, v, 2.0)

        # Driver -> 2-pin passive, and 2-pin passive -> sink
        for u in drv_all:
            for p in passives_here:
                if p not in drv_all and p not in snk_all:
                    _add_dir(u, p, 1.5)
        for p in passives_here:
            for v in snk_all:
                if p not in drv_all and p not in snk_all:
                    _add_dir(p, v, 1.5)

        # Connector source/sink disambiguation
        for cn in conns_here:
            if cn not in snk_elec and not (drv_elec - {cn}):
                for other in cidxs:
                    if other != cn and other not in drv_elec:
                        _add_dir(cn, other, 1.0)
            elif drv_elec - {cn}:
                for u in (drv_elec - {cn}):
                    _add_dir(u, cn, 2.5)

    # 2. Propagate direction across 2-pin series passive chains (driver -> R1 -> C1 -> sink)
    # Use BFS distance from strong sources (drivers / input CONNs) and reverse BFS from strong sinks
    strong_sources = {u for u, _ in dir_edges_raw.keys() if not any(v == u for _, v in dir_edges_raw.keys())}
    strong_sinks = {v for _, v in dir_edges_raw.keys() if not any(u == v for u, _ in dir_edges_raw.keys())}
    if not strong_sources:
        strong_sources = {ci for ci, c in enumerate(comps) if c.category == "CONN"}
    if strong_sources:
        dist_src = [-1] * n_c
        dq: deque[int] = deque()
        for s in sorted(strong_sources):
            dist_src[s] = 0
            dq.append(s)
        while dq:
            u = dq.popleft()
            for v in sorted(sig_adj_undir[u]):
                if dist_src[v] == -1:
                    dist_src[v] = dist_src[u] + 1
                    dq.append(v)
        dist_snk = [-1] * n_c
        if strong_sinks:
            dq2: deque[int] = deque()
            for t in sorted(strong_sinks):
                dist_snk[t] = 0
                dq2.append(t)
            while dq2:
                u = dq2.popleft()
                for v in sorted(sig_adj_undir[u]):
                    if dist_snk[v] == -1:
                        dist_snk[v] = dist_snk[u] + 1
                        dq2.append(v)
        # Direct undirected passive-to-passive edges ONLY when strictly monotonic in BFS distance
        for u in range(n_c):
            if len(comps[u].pins) != 2 or dist_src[u] < 0:
                continue
            for v in sig_adj_undir[u]:
                if len(comps[v].pins) != 2 or dist_src[v] < 0:
                    continue
                if dist_src[u] < dist_src[v] and (dist_snk[u] < 0 or dist_snk[v] < 0 or dist_snk[u] > dist_snk[v]):
                    _add_dir(u, v, 0.8)

    # Resolve conflicting reciprocal edges by keeping strictly stronger weight; ties drop both (undirected)
    dir_adj: List[List[int]] = [[] for _ in range(n_c)]
    clean_edges: List[Tuple[int, int]] = []
    seen_pairs: Set[Tuple[int, int]] = set()
    for (u, v), w in dir_edges_raw.items():
        if (u, v) in seen_pairs or (v, u) in seen_pairs:
            continue
        seen_pairs.add((u, v))
        w_rev = dir_edges_raw.get((v, u), 0.0)
        if w > w_rev + 1e-6:
            dir_adj[u].append(v)
            clean_edges.append((u, v))
        elif w_rev > w + 1e-6:
            dir_adj[v].append(u)
            clean_edges.append((v, u))

    # 3. Tarjan SCC condensation so feedback loops never create DAG contradictions
    index_counter = 0
    indices = [-1] * n_c
    lowlink = [0] * n_c
    on_stack = [False] * n_c
    stack: List[int] = []
    scc_id = [-1] * n_c
    sccs: List[List[int]] = []

    def _strongconnect(v: int) -> None:
        nonlocal index_counter
        # Iterative Tarjan to avoid recursion limits on large sheets
        call_stack: List[Tuple[int, int]] = [(v, 0)]
        indices[v] = lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack[v] = True
        while call_stack:
            u, ni_idx = call_stack[-1]
            if ni_idx < len(dir_adj[u]):
                call_stack[-1] = (u, ni_idx + 1)
                w = dir_adj[u][ni_idx]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent_u = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent_u]:
                        lowlink[parent_u] = lowlink[u]
                if lowlink[u] == indices[u]:
                    cid = len(sccs)
                    comp_list: List[int] = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        scc_id[w] = cid
                        comp_list.append(w)
                        if w == u:
                            break
                    sccs.append(comp_list)

    for v in range(n_c):
        if indices[v] == -1:
            _strongconnect(v)

    n_scc = len(sccs)
    scc_out: List[Set[int]] = [set() for _ in range(n_scc)]
    scc_in: List[Set[int]] = [set() for _ in range(n_scc)]
    for u, v in clean_edges:
        su, sv = scc_id[u], scc_id[v]
        if su != sv:
            scc_out[su].add(sv)
            scc_in[sv].add(su)

    # Topological order on condensed DAG
    in_deg_scc = [len(scc_in[s]) for s in range(n_scc)]
    q_topo: deque[int] = deque(s for s in range(n_scc) if in_deg_scc[s] == 0)
    topo_order: List[int] = []
    while q_topo:
        s = q_topo.popleft()
        topo_order.append(s)
        for nxt in sorted(scc_out[s]):
            in_deg_scc[nxt] -= 1
            if in_deg_scc[nxt] == 0:
                q_topo.append(nxt)

    # Longest-path forward rank l(s) and reverse rank r(s)
    l_rank = [0] * n_scc
    for s in topo_order:
        for nxt in scc_out[s]:
            if l_rank[s] + 1 > l_rank[nxt]:
                l_rank[nxt] = l_rank[s] + 1

    r_rank = [0] * n_scc
    for s in reversed(topo_order):
        for prev in scc_in[s]:
            if r_rank[s] + 1 > r_rank[prev]:
                r_rank[prev] = r_rank[s] + 1

    # Reachability in condensed DAG (for strict causal ordered pairs!)
    reachable: List[Set[int]] = [set() for _ in range(n_scc)]
    for s in reversed(topo_order):
        acc: Set[int] = set(scc_out[s])
        for nxt in scc_out[s]:
            acc.update(reachable[nxt])
        reachable[s] = acc

    # Weakly connected component IDs over signal graph
    wcc_id = [-1] * n_c
    cur_wcc = 0
    for i in range(n_c):
        if wcc_id[i] != -1:
            continue
        dq_w: deque[int] = deque([i])
        wcc_id[i] = cur_wcc
        while dq_w:
            u = dq_w.popleft()
            for v in sig_adj_undir[u]:
                if wcc_id[v] == -1:
                    wcc_id[v] = cur_wcc
                    dq_w.append(v)
        cur_wcc += 1

    # Compute canonical horizontal flow_x (strictly identical for isomorphic channels!)
    stage_neutral = {"CONN": 0.25, "TVS": 0.36, "FB": 0.38, "L": 0.42, "IC": 0.50}
    for ci, c in enumerate(comps):
        s = scc_id[ci]
        span = l_rank[s] + r_rank[s]
        if span > 0:
            fx = 0.08 + 0.84 * (float(l_rank[s]) / float(span))
        else:
            fx = stage_neutral.get(c.category, 0.50)
        flow_target[ci, 0] = float(np.clip(fx, 0.05, 0.95))

    # 4. Compute canonical vertical rail & anchor flow_y (positive power UP, GND/neg DOWN!)
    y_base = np.zeros((n_c,), dtype=np.float32)
    y_fixed = np.zeros((n_c,), dtype=bool)
    for ci, c in enumerate(comps):
        has_p = False
        has_g = False
        for sp in c.pins:
            no = net_by_name.get(sp.net_name)
            if no is None:
                continue
            if no.is_gnd or no.is_neg_rail:
                has_g = True
            elif no.is_power:
                has_p = True
        if has_p and not has_g:
            y_base[ci] = 0.85
            y_fixed[ci] = True
        elif has_g and not has_p:
            y_base[ci] = -0.85
            y_fixed[ci] = True
        else:
            # Check multi-pin IC top/bottom pin anchor attachment (100% G5 safe!)
            tb_bias = 0.0
            tb_cnt = 0
            for ni in comp_sig_nets[ci]:
                for cj, pnum in nets[ni].pin_refs:
                    if cj != ci and len(comps[cj].pins) >= 3:
                        sp_ic = next((p for p in comps[cj].pins if p.number == pnum), None)
                        if sp_ic is not None:
                            if sp_ic.lib_side == "T":
                                tb_bias += 0.55
                                tb_cnt += 1
                            elif sp_ic.lib_side == "B":
                                tb_bias -= 0.55
                                tb_cnt += 1
            if tb_cnt > 0:
                y_base[ci] = float(np.clip(tb_bias / tb_cnt, -0.60, 0.60))
            else:
                y_base[ci] = 0.0

    # Harmonic 2-hop rail propagation for non-fixed signal components (e.g. voltage divider legs)
    y_cur = y_base.copy()
    for _ in range(2):
        y_nxt = y_cur.copy()
        for ci in range(n_c):
            if y_fixed[ci]:
                continue
            nbs = sig_adj_undir[ci]
            if nbs:
                nb_mean = float(np.mean([y_cur[nb] for nb in nbs]))
                y_nxt[ci] = float(np.clip(0.35 * y_base[ci] + 0.65 * nb_mean, -0.78, 0.78))
        y_cur = y_nxt
    flow_target[:n_c, 1] = np.clip(y_cur, -0.92, 0.92)

    # Net node flow coordinates
    for ni, net in enumerate(nets):
        u = n_c + ni
        if net.comp_indices:
            flow_target[u, 0] = float(np.mean([flow_target[ci, 0] for ci in net.comp_indices]))
            if net.is_gnd or net.is_neg_rail:
                flow_target[u, 1] = -0.92
            elif net.is_power:
                flow_target[u, 1] = 0.92
            else:
                flow_target[u, 1] = float(np.mean([flow_target[ci, 1] for ci in net.comp_indices]))
        else:
            flow_target[u, 0] = 0.50
            flow_target[u, 1] = -0.92 if (net.is_gnd or net.is_neg_rail) else (0.92 if net.is_power else 0.0)

    # 5. Extract identifiable ordered pairs (i, j) where i strictly precedes j (unidentifiable masked out!)
    pairs_x: List[Tuple[int, int]] = []
    for i in range(n_c):
        si = scc_id[i]
        reach_i = reachable[si]
        for j in range(n_c):
            if i == j or wcc_id[i] != wcc_id[j]:
                continue
            sj = scc_id[j]
            if sj in reach_i and (flow_target[j, 0] - flow_target[i, 0]) >= 0.05:
                pairs_x.append((i, j))
    # Fallback within same WCC when DAG has disjoint branches with distinct topological ranks
    if len(pairs_x) < 2:
        for i in range(n_c):
            for j in range(n_c):
                if i != j and wcc_id[i] == wcc_id[j] and (flow_target[j, 0] - flow_target[i, 0]) >= 0.12:
                    pairs_x.append((i, j))

    pairs_y: List[Tuple[int, int]] = []
    for i in range(n_c):
        for j in range(n_c):
            if i == j:
                continue
            dy = float(flow_target[j, 1] - flow_target[i, 1])
            # Strong global rail contrast (e.g. pull-down vs pull-up) or local same-WCC vertical hierarchy
            if dy >= 0.45 or (wcc_id[i] == wcc_id[j] and dy >= 0.15):
                pairs_y.append((i, j))

    # Deterministic cap to keep training batches fast & balanced
    if len(pairs_x) > 512:
        step = max(1, len(pairs_x) // 512)
        pairs_x = pairs_x[::step][:512]
    if len(pairs_y) > 512:
        step = max(1, len(pairs_y) // 512)
        pairs_y = pairs_y[::step][:512]

    return {
        "flow_target": flow_target,
        "dag_pairs_x": np.array(pairs_x, dtype=np.int64).reshape(-1, 2),
        "dag_pairs_y": np.array(pairs_y, dtype=np.int64).reshape(-1, 2),
        "dag_edges": clean_edges,
        "scc_ids": scc_id,
    }


def _compute_human_flow_targets(
    sheet: SchSheetData,
    gt_blocks: np.ndarray,
) -> np.ndarray:
    """Legacy human-layout flow targets kept strictly as diagnostic reference."""
    comps = sheet.components
    nets = sheet.nets
    n_c = len(comps)
    n_n = len(nets)
    n_tot = n_c + n_n
    flow_target = np.zeros((n_tot, 2), dtype=np.float32)

    net_by_name = {n.name: n for n in nets}
    rail_pot = np.zeros((n_c,), dtype=np.float32)
    stage_prior = np.zeros((n_c,), dtype=np.float32)
    for ci, c in enumerate(comps):
        has_p, has_g = False, False
        for sp in c.pins:
            no = net_by_name.get(sp.net_name)
            if no is None:
                continue
            if no.is_gnd or no.is_neg_rail:
                has_g = True
            elif no.is_power:
                has_p = True
        if has_p and not has_g:
            rail_pot[ci] = 0.85
        elif has_g and not has_p:
            rail_pot[ci] = -0.85
        else:
            rail_pot[ci] = 0.0
        if c.category == "CONN":
            stage_prior[ci] = 0.15
        elif c.category in ("TVS", "FB", "L"):
            stage_prior[ci] = 0.30
        elif c.category == "IC":
            stage_prior[ci] = 0.55
        else:
            stage_prior[ci] = 0.50

    uniq_blocks = sorted(set(gt_blocks.tolist()))
    blk_to_comps: Dict[int, List[int]] = defaultdict(list)
    for ci, b in enumerate(gt_blocks.tolist()):
        blk_to_comps[b].append(ci)

    if len(uniq_blocks) <= 1:
        xs = [c.x_mm for c in comps]
        ys = [c.y_mm for c in comps]
        min_x, span_x = min(xs), max(25.4, max(xs) - min(xs))
        min_y, span_y = min(ys), max(25.4, max(ys) - min(ys))
        for ci, c in enumerate(comps):
            fx = 0.05 + 0.90 * ((c.x_mm - min_x) / span_x)
            fy = 0.90 - 1.80 * ((c.y_mm - min_y) / span_y)
            flow_target[ci, 0] = float(np.clip(fx, 0.03, 0.97))
            flow_target[ci, 1] = float(np.clip(0.75 * fy + 0.25 * rail_pot[ci], -0.97, 0.97))
    else:
        # Order blocks along inter-block signal flow / stage + human block X
        blk_x_mean = {b: float(np.mean([comps[ci].x_mm for ci in cis])) for b, cis in blk_to_comps.items()}
        blk_stage = {}
        for b, cis in blk_to_comps.items():
            # Input blocks (CONN / high power fraction) lean left, IC blocks center, driver/output right
            st_m = float(np.mean([stage_prior[ci] for ci in cis]))
            blk_stage[b] = (st_m, blk_x_mean[b])
        sorted_blks = sorted(uniq_blocks, key=lambda b: (blk_x_mean[b] * 0.002 + blk_stage[b][0]))
        blk_rank_x = {b: (idx / max(1, len(sorted_blks) - 1)) for idx, b in enumerate(sorted_blks)}

        for b, cis in blk_to_comps.items():
            bxs = [comps[ci].x_mm for ci in cis]
            bys = [comps[ci].y_mm for ci in cis]
            bmin_x, bspan_x = min(bxs), max(15.0, max(bxs) - min(bxs))
            bmin_y, bspan_y = min(bys), max(15.0, max(bys) - min(bys))
            bx_rank = blk_rank_x[b]
            for ci in cis:
                lx = ((comps[ci].x_mm - bmin_x) / bspan_x) if len(cis) >= 2 else 0.5
                ly = (0.90 - 1.80 * ((comps[ci].y_mm - bmin_y) / bspan_y)) if len(cis) >= 2 else 0.0
                fx = 0.55 * bx_rank + 0.45 * lx
                fy = 0.65 * ly + 0.35 * rail_pot[ci]
                flow_target[ci, 0] = float(np.clip(fx, 0.03, 0.97))
                flow_target[ci, 1] = float(np.clip(fy, -0.97, 0.97))

    for ni, net in enumerate(nets):
        u = n_c + ni
        if net.comp_indices:
            flow_target[u, 0] = float(np.mean([flow_target[ci, 0] for ci in net.comp_indices]))
            if net.is_gnd or net.is_neg_rail:
                flow_target[u, 1] = -0.92
            elif net.is_power:
                flow_target[u, 1] = 0.92
            else:
                flow_target[u, 1] = float(np.mean([flow_target[ci, 1] for ci in net.comp_indices]))
    return flow_target


def build_layout_graph_from_sheet(
    sheet: SchSheetData,
    split: str = "train",
    board_id: str = "",
    repo: str = "",
    include_targets: bool = True,
) -> Dict[str, Any]:
    """Convert a parsed SchSheetData into bipartite Component-Net tensors (and targets)."""
    comps = sheet.components
    nets = sheet.nets
    n_c = len(comps)
    n_n = len(nets)
    n_tot = n_c + n_n

    net_by_name: Dict[str, SchNetInfo] = {n.name: n for n in nets}
    comp_to_net_indices: List[List[int]] = [[] for _ in range(n_c)]
    for ni, net in enumerate(nets):
        for ci in net.comp_indices:
            if 0 <= ci < n_c:
                comp_to_net_indices[ci].append(ni)

    ic_set = {i for i, c in enumerate(comps) if len(c.pins) >= 3}
    big_ic_set = {i for i, c in enumerate(comps) if len(c.pins) >= 4}
    conn_set = {i for i, c in enumerate(comps) if c.category == "CONN"}
    net_touches_ic = [any(ci in big_ic_set for ci in net.comp_indices) for net in nets]
    net_touches_conn = [any(ci in conn_set for ci in net.comp_indices) for net in nets]
    net_ic_deg = [sum(1 for ci in net.comp_indices if ci in big_ic_set) for net in nets]

    # Map each net to which sides of multi-pin ICs it touches (purely from lib_symbols -> 100% G5 invariant!)
    net_ic_lr_frac = np.zeros((n_n,), dtype=np.float32)
    net_ic_tb_frac = np.zeros((n_n,), dtype=np.float32)
    net_ic_sides_by_comp: List[Dict[int, Set[str]]] = [defaultdict(set) for _ in range(n_n)]
    for ni, net in enumerate(nets):
        lr_c, tb_c, mp_c = 0, 0, 0
        for ci, pnum in net.pin_refs:
            if ci in ic_set:
                sp = next((p for p in comps[ci].pins if p.number == pnum), None)
                if sp is not None:
                    mp_c += 1
                    sd = sp.lib_side
                    net_ic_sides_by_comp[ni][ci].add(sd)
                    if sd in ("L", "R"):
                        lr_c += 1
                    else:
                        tb_c += 1
        if mp_c > 0:
            net_ic_lr_frac[ni] = lr_c / mp_c
            net_ic_tb_frac[ni] = tb_c / mp_c

    # Detect whether removing signal net ni leaves its endpoints > 3 hops apart (cross-subcircuit span!)
    sig_comp_adj: List[Set[int]] = [set() for _ in range(n_c)]
    for net in nets:
        if not net.is_power and not net.is_gnd and len(net.comp_indices) <= 8:
            for a in net.comp_indices:
                for b in net.comp_indices:
                    if a != b:
                        sig_comp_adj[a].add(b)

    node_feats = np.zeros((n_tot, SCH_NODE_FEAT_DIM), dtype=np.float32)
    pin_side_feats = np.zeros((n_tot, SCH_PIN_SIDE_DIM), dtype=np.float32)

    for ci, c in enumerate(comps):
        node_feats[ci, 0] = 1.0
        node_feats[ci, 2 + SCH_CAT_TO_IDX.get(c.category, SCH_CAT_TO_IDX["OTHER"])] = 1.0

        n_pins = max(1, len(c.pins))
        pwr_pins = gnd_pins = sig_pins = ic_links = conn_links = 0
        lr_hits = tb_hits = exp_hits = bus_hits = 0.0
        pin_net_objs: List[Optional[SchNetInfo]] = []
        for sp in c.pins:
            no = net_by_name.get(sp.net_name)
            pin_net_objs.append(no)
            if no is None:
                continue
            if no.is_gnd or no.is_neg_rail:
                gnd_pins += 1
            elif no.is_power:
                pwr_pins += 1
            else:
                sig_pins += 1
            if net_touches_ic[no.net_id]:
                ic_links += 1
            if net_touches_conn[no.net_id]:
                conn_links += 1
            lr_hits += float(net_ic_lr_frac[no.net_id])
            tb_hits += float(net_ic_tb_frac[no.net_id])
            if is_explicit_net_name(no.name):
                exp_hits += 1.0
            if is_bus_protocol_net(no.name):
                bus_hits += 1.0

        node_feats[ci, 14] = sig_pins / n_pins
        node_feats[ci, 15] = 1.0 if pwr_pins > 0 else 0.0
        node_feats[ci, 16] = 1.0 if gnd_pins > 0 else 0.0
        node_feats[ci, 17] = math.log1p(n_pins) / 5.0
        node_feats[ci, 18] = 1.0 if len(c.pins) == 2 else 0.0
        node_feats[ci, 19] = 1.0 if len(c.pins) >= 3 else 0.0
        node_feats[ci, 20] = 1.0 if c.is_polarized else 0.0
        node_feats[ci, 21:24] = c.val_feats

        node_feats[ci, 24] = min(len(c.ref), 12) / 12.0
        node_feats[ci, 25] = min(len(c.value), 16) / 16.0
        node_feats[ci, 26] = min(pwr_pins + gnd_pins, 4) / 4.0
        perim_grid = max(1.0, (c.lib_body_w_mm + c.lib_body_h_mm) / SCH_GRID_MM)
        node_feats[ci, 27] = min(4.0, n_pins / perim_grid) / 4.0

        if len(c.pins) == 2:
            no0, no1 = pin_net_objs[0], pin_net_objs[1]
            if no0 is not None:
                node_feats[ci, 28] = 1.0 if (no0.is_power and not no0.is_neg_rail) else 0.0
                node_feats[ci, 29] = 1.0 if (no0.is_gnd or no0.is_neg_rail) else 0.0
            if no1 is not None:
                node_feats[ci, 30] = 1.0 if (no1.is_power and not no1.is_neg_rail) else 0.0
                node_feats[ci, 31] = 1.0 if (no1.is_gnd or no1.is_neg_rail) else 0.0

        node_feats[ci, 32] = ic_links / n_pins
        node_feats[ci, 33] = conn_links / n_pins

        is_bridge_cand = 0.0
        asym_sig = 0.0
        same_ic_vert_bridge = 0.0
        same_ic_horiz_bridge = 0.0
        if len(c.pins) == 2 and pin_net_objs[0] is not None and pin_net_objs[1] is not None:
            no0, no1 = pin_net_objs[0], pin_net_objs[1]
            if (no0.is_power and no1.is_gnd) or (no1.is_power and no0.is_gnd):
                asym_sig = 1.0
            elif not no0.is_power and not no0.is_gnd and not no1.is_power and not no1.is_gnd and no0.net_id != no1.net_id:
                shared_ics = (set(no0.comp_indices) & set(no1.comp_indices)) & ic_set
                if shared_ics:
                    is_bridge_cand = 1.0
                    for ic_i in shared_ics:
                        s0 = net_ic_sides_by_comp[no0.net_id].get(ic_i, set())
                        s1 = net_ic_sides_by_comp[no1.net_id].get(ic_i, set())
                        if (("L" in s0 and "L" in s1) or ("R" in s0 and "R" in s1)):
                            same_ic_vert_bridge = 1.0
                        if (("T" in s0 and "T" in s1) or ("B" in s0 and "B" in s1)):
                            same_ic_horiz_bridge = 1.0
                d0, d1 = net_ic_deg[no0.net_id], net_ic_deg[no1.net_id]
                if d0 != d1:
                    asym_sig = 0.5 if d0 > d1 else -0.5

        node_feats[ci, 34] = is_bridge_cand
        node_feats[ci, 35] = asym_sig
        node_feats[ci, 36] = lr_hits / n_pins
        node_feats[ci, 37] = tb_hits / n_pins
        node_feats[ci, 38] = same_ic_vert_bridge
        node_feats[ci, 39] = same_ic_horiz_bridge
        node_feats[ci, 40] = exp_hits / n_pins
        node_feats[ci, 41] = bus_hits / n_pins
        node_feats[ci, 42] = 0.15 if c.category == "CONN" else (0.55 if c.category == "IC" else 0.5)
        node_feats[ci, 43] = 1.0 if (pwr_pins > 0 and gnd_pins == 0) else (-1.0 if (gnd_pins > 0 and pwr_pins == 0) else 0.0)

        pin_side_feats[ci, 0:4] = c.lib_pin_side_fracs
        pin_side_feats[ci, 4] = min(c.lib_body_w_mm / 50.0, 2.0)
        pin_side_feats[ci, 5] = min(c.lib_body_h_mm / 50.0, 2.0)
        pin_side_feats[ci, 6] = 1.0 if c.is_multi_unit else 0.0
        pin_side_feats[ci, 7:11] = c.lib_pin_elec_fracs
        pin_side_feats[ci, 11] = min(10.0, max(0.1, c.lib_body_h_mm / max(c.lib_body_w_mm, 1.0))) / 10.0

    for ni, net in enumerate(nets):
        u = n_c + ni
        deg = max(1, len(net.pin_refs))
        node_feats[u, 1] = 1.0
        is_sig = not net.is_power and not net.is_gnd
        node_feats[u, 14] = 1.0 if is_sig else 0.0
        node_feats[u, 15] = 1.0 if (net.is_power and not net.is_neg_rail) else 0.0
        node_feats[u, 16] = 1.0 if (net.is_gnd or net.is_neg_rail) else 0.0
        node_feats[u, 17] = math.log1p(deg) / 5.0
        node_feats[u, 24] = min(len(net.name), 16) / 16.0
        node_feats[u, 26] = (1.0 if (net.is_power or net.is_gnd) else 0.0) * min(deg, 16) / 16.0
        node_feats[u, 27] = min(deg, 32) / 32.0
        node_feats[u, 32] = 1.0 if net_touches_ic[ni] else 0.0
        node_feats[u, 33] = 1.0 if net_touches_conn[ni] else 0.0

        node_feats[u, 36] = float(net_ic_lr_frac[ni])
        node_feats[u, 37] = float(net_ic_tb_frac[ni])
        node_feats[u, 38] = 1.0 if is_explicit_net_name(net.name) else 0.0
        node_feats[u, 39] = 1.0 if is_bus_protocol_net(net.name) else 0.0
        node_feats[u, 40] = 1.0 if (len(net.comp_indices) >= 2 and net_ic_deg[ni] >= 2) else 0.0
        node_feats[u, 41] = min(1.0, net_ic_deg[ni] / 3.0)
        node_feats[u, 42] = 1.0 if all(len(comps[ci].pins) <= 2 for ci in net.comp_indices) else 0.0
        node_feats[u, 43] = 1.0 if (net.is_power and not net.is_neg_rail) else (-1.0 if (net.is_gnd or net.is_neg_rail) else 0.0)

        side_cnt = [0.0, 0.0, 0.0, 0.0]
        elec_cnt = [0.0, 0.0, 0.0, 0.0]
        mp_tot = 0
        comp_pin_counts = []
        for ci, pnum in net.pin_refs:
            comp_pin_counts.append(len(comps[ci].pins))
            sp = next((p for p in comps[ci].pins if p.number == pnum), None)
            if sp is not None:
                if len(comps[ci].pins) >= 3:
                    mp_tot += 1
                    side_cnt[{"L": 0, "R": 1, "T": 2, "B": 3}.get(sp.lib_side, 0)] += 1.0
                if "power" in sp.elec_type:
                    elec_cnt[0] += 1.0
                elif sp.elec_type in ("input", "tri_state"):
                    elec_cnt[1] += 1.0
                elif sp.elec_type in ("output", "open_collector", "open_emitter"):
                    elec_cnt[2] += 1.0
                else:
                    elec_cnt[3] += 1.0
        if mp_tot > 0:
            pin_side_feats[u, 0:4] = [v / mp_tot for v in side_cnt]
        pin_side_feats[u, 4:8] = [v / deg for v in elec_cnt]
        if comp_pin_counts:
            pin_side_feats[u, 8] = min(1.0, float(np.mean(comp_pin_counts)) / 32.0)
            pin_side_feats[u, 9] = min(1.0, float(min(comp_pin_counts)) / 32.0)
            pin_side_feats[u, 10] = min(1.0, float(max(comp_pin_counts)) / 32.0)
        pin_side_feats[u, 11] = 1.0 if len(net.comp_indices) >= 5 else 0.0

    # Build 8-Relation Adjacency Tensor [8, n_tot, n_tot]
    adj = np.zeros((SCH_NUM_RELATIONS, n_tot, n_tot), dtype=np.float32)
    comp_deg = np.maximum(1.0, np.array([len(c.pins) for c in comps], dtype=np.float32))
    net_deg = np.maximum(1.0, np.array([len(n.pin_refs) for n in nets], dtype=np.float32))

    for ni, net in enumerate(nets):
        u = n_c + ni
        rel_main = 2 if (net.is_gnd or net.is_neg_rail) else (1 if net.is_power else 0)
        for ci, pnum in net.pin_refs:
            w = 1.0 / math.sqrt(float(comp_deg[ci] * net_deg[ni]))
            adj[rel_main, ci, u] = max(adj[rel_main, ci, u], w)
            adj[rel_main, u, ci] = max(adj[rel_main, u, ci], w)

            c_obj = comps[ci]
            sp = next((p for p in c_obj.pins if p.number == pnum), None)
            # Rel 4/5: Multi-pin IC Horizontal (L/R) vs Vertical (T/B) pin exit!
            if len(c_obj.pins) >= 3 and sp is not None:
                rel_hv = 4 if sp.lib_side in ("L", "R") else 5
                adj[rel_hv, ci, u] = max(adj[rel_hv, ci, u], w)
                adj[rel_hv, u, ci] = max(adj[rel_hv, u, ci], w)

            # Rel 6/7: Pin0 vs Pin1 (2-pin, G5 invariant) or elec_type / L-T vs R-B (multi-pin)
            if len(c_obj.pins) == 2:
                rel_dir = 6 if c_obj.pins[0].number == pnum else 7
            else:
                if sp is not None and sp.elec_type in ("output", "power_out", "open_collector", "open_emitter"):
                    rel_dir = 7
                elif sp is not None and sp.elec_type in ("input",):
                    rel_dir = 6
                else:
                    rel_dir = 6 if (sp is None or sp.lib_side in ("L", "T")) else 7
            adj[rel_dir, ci, u] = max(adj[rel_dir, ci, u], w)
            adj[rel_dir, u, ci] = max(adj[rel_dir, u, ci], w)

        if rel_main == 0 and 2 <= len(net.comp_indices) <= 6:
            cidxs = net.comp_indices
            w_cc = 1.0 / max(1.0, float(len(cidxs) - 1))
            for a_i in range(len(cidxs)):
                for b_i in range(a_i + 1, len(cidxs)):
                    ca, cb = cidxs[a_i], cidxs[b_i]
                    adj[3, ca, cb] = max(adj[3, ca, cb], w_cc)
                    adj[3, cb, ca] = max(adj[3, cb, ca], w_cc)

    out: Dict[str, Any] = {
        "board_id": board_id,
        "repo": repo,
        "split": split,
        "path": sheet.path,
        "n_comps": n_c,
        "n_nets": n_n,
        "node_feats": node_feats,
        "pin_side_feats": pin_side_feats,
        "adj": adj,
    }
    if not include_targets:
        return out

    # Head 1: Clean functional blocks
    blk_list, has_explicit_rects = _compute_ground_truth_blocks(sheet)
    gt_blocks = np.array(blk_list, dtype=np.int64)

    # Head 2: Directed driver->net->sink DAG flow target + identifiable ordered pairs (zero isomorphic penalty!)
    dag_info = extract_directed_flow_dag(sheet)
    flow_target = dag_info["flow_target"]
    human_flow_target = _compute_human_flow_targets(sheet, gt_blocks)

    # Head 3: Pin-Axis Intent (5), Polarity Flip (2), Suggest Mirror X (1)
    axis_target = np.zeros((n_c,), dtype=np.int64)
    pol_target = np.zeros((n_c,), dtype=np.int64)
    mir_target = np.zeros((n_c,), dtype=np.float32)
    is_2pin_mask = np.zeros((n_c,), dtype=np.float32)

    for ci, c in enumerate(comps):
        if len(c.pins) == 2:
            is_2pin_mask[ci] = 1.0
            p0, p1 = c.pins[0], c.pins[1]
            dx = abs(p1.x_mm - p0.x_mm)
            dy = abs(p1.y_mm - p0.y_mm)
            no0 = net_by_name.get(p0.net_name)
            no1 = net_by_name.get(p1.net_name)
            pwr0 = no0 is not None and no0.is_power and not no0.is_neg_rail
            gnd0 = no0 is not None and (no0.is_gnd or no0.is_neg_rail)
            pwr1 = no1 is not None and no1.is_power and not no1.is_neg_rail
            gnd1 = no1 is not None and (no1.is_gnd or no1.is_neg_rail)
            is_bridge = node_feats[ci, 34] > 0.5

            if dy > dx * 1.1:
                if (gnd0 or gnd1) and not (pwr0 or pwr1):
                    axis_target[ci] = PIN_AXIS_TO_IDX["vertical_to_gnd_down"]
                elif pwr0 or pwr1:
                    axis_target[ci] = PIN_AXIS_TO_IDX["vertical_to_power_up"]
                elif is_bridge:
                    axis_target[ci] = PIN_AXIS_TO_IDX["bridge_between_pins"]
                else:
                    axis_target[ci] = PIN_AXIS_TO_IDX["vertical_signal_flow"]
                pol_target[ci] = 0 if p0.y_mm <= p1.y_mm else 1
            else:
                if is_bridge and not (pwr0 or pwr1 or gnd0 or gnd1):
                    axis_target[ci] = PIN_AXIS_TO_IDX["bridge_between_pins"]
                else:
                    axis_target[ci] = PIN_AXIS_TO_IDX["horizontal_signal_flow"]
                pol_target[ci] = 0 if p0.x_mm <= p1.x_mm else 1
        else:
            rot_m = int(round(c.rot_deg)) % 180
            axis_target[ci] = PIN_AXIS_TO_IDX["vertical_signal_flow"] if rot_m == 90 else PIN_AXIS_TO_IDX["horizontal_signal_flow"]
            pol_target[ci] = 1 if (int(round(c.rot_deg)) % 360) in (180, 270) else 0
            mir_target[ci] = 1.0 if (c.mirror == "y" or (int(round(c.rot_deg)) % 360) == 180) else 0.0

    # Head 4: Net Policy [n_n]
    net_policy_target = np.array(
        [NET_POLICY_TO_IDX.get(net.policy, 0) for net in nets], dtype=np.int64
    )

    # Head 5: Slot Prior [n_c, 8]
    slot_target = np.zeros((n_c, 8), dtype=np.float32)
    attach_side_target = np.zeros((n_c,), dtype=np.int64)
    for ci, c in enumerate(comps):
        best_anc = -1
        best_score = -1e9
        for ni in comp_to_net_indices[ci]:
            net = nets[ni]
            if net.is_gnd:
                continue
            w_net = 2.0 if not net.is_power else 0.5
            for cj in net.comp_indices:
                if cj == ci:
                    continue
                d = math.hypot(comps[cj].x_mm - c.x_mm, comps[cj].y_mm - c.y_mm)
                sc = len(comps[cj].pins) * 10.0 * w_net - d * 0.2
                if sc > best_score:
                    best_score = sc
                    best_anc = cj
        if best_anc >= 0:
            anc = comps[best_anc]
            dx_mm = c.x_mm - anc.x_mm
            dy_mm = c.y_mm - anc.y_mm
            side = (0 if dx_mm < 0 else 1) if abs(dx_mm) >= abs(dy_mm) else (2 if dy_mm < 0 else 3)
            attach_side_target[ci] = side
            slot_target[ci, side] = 1.0
            slot_target[ci, 4] = float(np.clip(dx_mm / 25.4, -4.0, 4.0))
            slot_target[ci, 5] = float(np.clip(dy_mm / 25.4, -4.0, 4.0))
        else:
            attach_side_target[ci] = 1

        min_gx, min_gy = 20.32, 20.32
        ax0, ay0, ax1, ay1 = c.full_bbox
        for tb in (c.ref_text_bbox, c.val_text_bbox):
            if tb is not None:
                ax0 = min(ax0, tb[0]); ay0 = min(ay0, tb[1])
                ax1 = max(ax1, tb[2]); ay1 = max(ay1, tb[3])
        for cj, other in enumerate(comps):
            if cj == ci:
                continue
            bx0, by0, bx1, by1 = other.full_bbox
            gap_x = max(0.0, max(ax0 - bx1, bx0 - ax1))
            gap_y = max(0.0, max(ay0 - by1, by0 - ay1))
            if gap_y < 5.0:
                min_gx = min(min_gx, gap_x)
            if gap_x < 5.0:
                min_gy = min(min_gy, gap_y)
        slot_target[ci, 6] = float(np.clip(min_gx / SCH_GRID_MM, 0.5, 8.0) / 8.0)
        slot_target[ci, 7] = float(np.clip(min_gy / SCH_GRID_MM, 0.5, 8.0) / 8.0)

    out.update({
        "gt_blocks": gt_blocks,
        "has_explicit_rects": has_explicit_rects,
        "flow_target": flow_target,
        "human_flow_target": human_flow_target,
        "dag_pairs_x": dag_info["dag_pairs_x"],
        "dag_pairs_y": dag_info["dag_pairs_y"],
        "axis_target": axis_target,
        "pol_target": pol_target,
        "mir_target": mir_target,
        "is_2pin_mask": is_2pin_mask,
        "net_policy_target": net_policy_target,
        "attach_side_target": attach_side_target,
        "slot_target": slot_target,
    })
    return out


def _compute_flow_targets(sheet: SchSheetData, gt_blocks: np.ndarray) -> np.ndarray:
    """Backward-compatible wrapper returning V3 canonical DAG flow targets."""
    return extract_directed_flow_dag(sheet)["flow_target"]


def build_all_datasets(
    max_nodes: int = 360,
    out_dir: Optional[Path] = None,
    file_prefix: str = "layout_",
) -> Dict[str, int]:
    t0 = time.time()
    update_status("stage3_building_layout_dataset")
    curated_path = LAB_ROOT / "data" / "curated_sheets.json"
    curated = json.loads(curated_path.read_text(encoding="utf-8"))
    kept = curated["kept_sheets"]

    target_dir = out_dir if out_dir is not None else (LAB_ROOT / "data" / "processed")
    target_dir.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    skipped = 0
    for idx, rec in enumerate(kept, 1):
        sheet = parse_kicad_sch_sheet(rec["path"])
        if sheet is None or len(sheet.components) < 5 or len(sheet.nets) < 2:
            skipped += 1
            continue
        if len(sheet.components) + len(sheet.nets) > max_nodes:
            skipped += 1
            continue
        g = build_layout_graph_from_sheet(
            sheet,
            split=rec["split"],
            board_id=rec["board_id"],
            repo=rec["repo"],
            include_targets=True,
        )
        splits[rec["split"]].append(g)
        if idx % 400 == 0:
            print(f"[{idx}/{len(kept)}] built train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}", flush=True)

    for sp, items in splits.items():
        with open(target_dir / f"{file_prefix}{sp}.pkl", "wb") as fh:
            pickle.dump(items, fh, protocol=pickle.HIGHEST_PROTOCOL)

    counts = {sp: len(items) for sp, items in splits.items()}
    print(f"Saved layout dataset in {time.time()-t0:.1f}s: {counts} (skipped={skipped})", flush=True)
    update_status("stage3_layout_dataset_done", extra={"layout_dataset_counts": counts})
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-nodes", type=int, default=360)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--file-prefix", type=str, default="layout_")
    args = ap.parse_args()
    out_p = Path(args.out_dir) if args.out_dir else None
    build_all_datasets(max_nodes=args.max_nodes, out_dir=out_p, file_prefix=args.file_prefix)
