"""Zero-leakage pure-topology detector for symmetric pairs and RC/LC filter chains.

Never touches component placement coordinates (comp.x, comp.y, pad.abs_x, pad.abs_y).
Uses ONLY netlist connectivity, intrinsic IC pin coordinates, and component categories/values.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple


_PARALLEL_BUS_RE = re.compile(
    r"^(?:d|a|dq|io|gpio|seg|led|p[a-h]|ch|pwm|adc|dac|col|row|bit|db|ad|data|addr|bus|in|out|key)_?\d+$",
    re.IGNORECASE,
)


def _tail_net(name: str) -> str:
    return (name or "").rsplit("/", 1)[-1].strip()


def _are_diff_net_names(name_a: str, name_b: str) -> bool:
    a, b = _tail_net(name_a), _tail_net(name_b)
    if not a or not b or a == b:
        return False
    if a.startswith(("Net-(", "$", "unconnected-")) or b.startswith(("Net-(", "$", "unconnected-")):
        return False
    if _PARALLEL_BUS_RE.match(a) and _PARALLEL_BUS_RE.match(b):
        return False
    pairs = [("+", "-"), ("_p", "_n"), ("_pos", "_neg"), ("dp", "dm"), ("_dp", "_dm"), ("p", "n"), ("_h", "_l")]
    al, bl = a.lower(), b.lower()
    for s1, s2 in pairs:
        for lhs, rhs in ((al, bl), (bl, al)):
            if lhs.endswith(s1) and rhs.endswith(s2) and lhs[:-len(s1)] == rhs[:-len(s2)] and len(lhs) > len(s1):
                return True
    return False


def _values_match(c1: Any, c2: Any) -> bool:
    if c1.category != c2.category:
        return False
    if abs(float(c1.length_mm) - float(c2.length_mm)) > 0.30 * max(float(c1.length_mm), 0.5):
        return False
    if c1.res_ohm is not None and c2.res_ohm is not None:
        return max(c1.res_ohm, c2.res_ohm) / max(min(c1.res_ohm, c2.res_ohm), 1e-6) <= 1.15
    if c1.cap_f is not None and c2.cap_f is not None:
        return max(c1.cap_f, c2.cap_f) / max(min(c1.cap_f, c2.cap_f), 1e-15) <= 1.15
    if c1.ind_h is not None and c2.ind_h is not None:
        return max(c1.ind_h, c2.ind_h) / max(min(c1.ind_h, c2.ind_h), 1e-12) <= 1.15
    v1 = (c1.value or "").strip().lower()
    v2 = (c2.value or "").strip().lower()
    return bool(v1 and v1 == v2)


def detect_topology_pairs_and_chains(
    board: Any,
    anchor_ic: Any,
    movable_entries: List[Dict[str, Any]],
    ic_intrinsic_pins: Dict[str, Any],
) -> Tuple[List[Tuple[str, str]], List[List[str]]]:
    """Detect symmetric differential/matched pairs and RC/LC filter chains using ONLY topology & values.

    Each item in `movable_entries` must have:
      - `comp`: ComponentInfo
      - `owner_pin_num`: str
      - `target_net_id`: int
      - `other_net_id`: int
    Returns:
      - `pairs`: list of `(ref_a, ref_b)`
      - `chains`: list of ordered `[inner_hf_cap_ref, ..., bulk_cap_ref, feed_res_ref]`
    """
    nets = board.nets
    by_ref = {e["comp"].ref: e for e in movable_entries}

    # 1. Symmetric / Differential passive pairs (zero placement coordinate usage!)
    pairs: List[Tuple[str, str]] = []
    used_in_pair: Set[str] = set()
    # Bridge nets connecting two adjacent IC pins
    bridged_pairs: Set[Tuple[int, int]] = set()
    for e in movable_entries:
        c = e["comp"]
        if c.category != "C":
            continue
        n1, n2 = e["target_net_id"], e["other_net_id"]
        if n1 > 0 and n2 > 0 and n1 != n2 and n1 in nets and n2 in nets:
            if not nets[n1].is_power and not nets[n1].is_gnd and not nets[n2].is_power and not nets[n2].is_gnd:
                bridged_pairs.add((min(n1, n2), max(n1, n2)))

    sig_entries = []
    for e in movable_entries:
        c = e["comp"]
        if c.category not in ("R", "C", "L", "FB"):
            continue
        n1, n2 = e["target_net_id"], e["other_net_id"]
        if n1 <= 0 or n2 <= 0 or n1 == n2:
            continue
        ni1, ni2 = nets.get(n1), nets.get(n2)
        if ni1 is None or ni2 is None or ni1.is_power or ni1.is_gnd or ni2.is_power or ni2.is_gnd:
            continue
        if ni1.global_degree > 6 or ni2.global_degree > 6:
            continue
        if c.category == "R" and c.res_ohm is not None and c.res_ohm <= 1.0:
            if not _are_diff_net_names(ni1.name, ni2.name):
                continue
        sig_entries.append(e)

    for i in range(len(sig_entries)):
        e1 = sig_entries[i]
        r1 = e1["comp"].ref
        if r1 in used_in_pair:
            continue
        ip1 = ic_intrinsic_pins.get(e1["owner_pin_num"])
        if ip1 is None:
            continue
        for j in range(i + 1, len(sig_entries)):
            e2 = sig_entries[j]
            r2 = e2["comp"].ref
            if r2 in used_in_pair:
                continue
            if e1["target_net_id"] == e2["target_net_id"] or e1["other_net_id"] == e2["other_net_id"]:
                continue
            if not _values_match(e1["comp"], e2["comp"]):
                continue
            ip2 = ic_intrinsic_pins.get(e2["owner_pin_num"])
            if ip2 is None:
                continue
            pin_sep = math.hypot(ip1.local_x - ip2.local_x, ip1.local_y - ip2.local_y)
            is_adj = e2["target_net_id"] in ip1.adj_sig_net_ids
            n1_name = nets[e1["target_net_id"]].name
            n2_name = nets[e2["target_net_id"]].name
            f1_name = nets[e1["other_net_id"]].name
            f2_name = nets[e2["other_net_id"]].name
            name_diff = _are_diff_net_names(n1_name, n2_name) or _are_diff_net_names(f1_name, f2_name)
            pair_t = (min(e1["target_net_id"], e2["target_net_id"]), max(e1["target_net_id"], e2["target_net_id"]))
            pair_f = (min(e1["other_net_id"], e2["other_net_id"]), max(e1["other_net_id"], e2["other_net_id"]))
            has_bridge = (pair_t in bridged_pairs) or (pair_f in bridged_pairs)
            if (is_adj or pin_sep <= 4.0) and (name_diff or has_bridge or is_adj):
                pairs.append((r1, r2))
                used_in_pair.add(r1)
                used_in_pair.add(r2)
                break

    # 2. RC/LC Power-Filter & Decoupling Chains grouped by (owner_pin_num, target_net_id)
    # Ordered purely by intrinsic physics: HF small cap -> Bulk large cap -> Series Feed R/FB/L
    by_pin_net: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for e in movable_entries:
        nid = e["target_net_id"]
        ni = nets.get(nid)
        if ni is None or ni.is_gnd:
            continue
        c = e["comp"]
        other_ni = nets.get(e["other_net_id"])
        is_cap_to_gnd = c.category == "C" and other_ni is not None and other_ni.is_gnd
        is_feed = (
            c.category in ("R", "FB", "L")
            and other_ni is not None
            and not other_ni.is_gnd
            and (
                (other_ni.is_power and not ni.is_power)
                or (other_ni.is_power and ni.is_power and ni.global_degree < other_ni.global_degree)
                or (not ni.is_power and not other_ni.is_power and (c.res_ohm is None or c.res_ohm <= 22000.0))
            )
        )
        if is_cap_to_gnd or is_feed:
            by_pin_net[(e["owner_pin_num"], nid)].append(e)

    chains: List[List[str]] = []
    for (pnum, nid), group in by_pin_net.items():
        if len(group) < 2:
            continue
        caps = [e for e in group if e["comp"].category == "C"]
        feeds = [e for e in group if e["comp"].category in ("R", "FB", "L")]
        # Only treat as ordered chain if we have >=1 cap and either >=1 feed OR >=2 caps of distinct size/val
        if not caps:
            continue
        if not feeds and len(caps) < 2:
            continue

        def _cap_order_key(e: Dict[str, Any]) -> Tuple[float, float, str]:
            c = e["comp"]
            cf = c.cap_f if (c.cap_f is not None and c.cap_f > 0) else (1e-7 if c.length_mm <= 2.3 else 1e-5)
            return (cf, float(c.length_mm), c.ref)

        caps.sort(key=_cap_order_key)
        feeds.sort(key=lambda e: e["comp"].ref)
        ordered = [e["comp"].ref for e in caps] + [e["comp"].ref for e in feeds]
        if len(ordered) >= 2:
            # Verify meaningful ordering (at least feed present OR cap ratio >= 4x)
            has_cap_hierarchy = len(caps) >= 2 and (
                (caps[-1]["comp"].cap_f or 1e-5) / max(caps[0]["comp"].cap_f or 1e-7, 1e-15) >= 4.0
                or caps[-1]["comp"].length_mm - caps[0]["comp"].length_mm >= 0.6
            )
            if feeds or has_cap_hierarchy:
                chains.append(ordered)

    return pairs, chains
