"""v2 Platform-independent schema extensions, upgraded V_* power-rail classifier,
and structural netlist fingerprint computation.

Strictly isolated from frozen v1 `src/schema.py`.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from .schema import (
    COMP_CATEGORIES,
    COMP_CAT_TO_IDX,
    GRAPH_EMB_DIM,
    NODE_FEAT_DIM,
    NUM_RELATIONS,
    NUM_ROLES,
    ROLE_CLASSES,
    ROLE_TO_IDX,
    BoardIR,
    ComponentInfo,
    NetInfo,
    PadInfo,
    classify_component,
    classify_net,
    clean_net_name,
    norm_log10_cap,
    norm_log10_freq,
    norm_log10_ind,
    norm_log10_res,
    parse_capacitance_f,
    parse_frequency_hz,
    parse_inductance_h,
    parse_resistance_ohm,
)

# v2 tensor dimensions (extends v1 pair_feats [0..15] with schematic coords [16..19])
PAIR_FEAT_DIM_V2: int = 20
PLACEMENT_PRIOR_DIM: int = 6

# Head 4 physical orientation index contract (V2_SPEC.md)
REL_ORIENT_TO_IDX: Dict[str, int] = {
    "radial_inward": 0,
    "radial_pin_facing_ic": 0,
    "radial_outward": 1,
    "radial_pin_away_ic": 1,
    "tangential": 2,
    "unknown": -1,
}
IDX_TO_REL_ORIENT: Dict[int, str] = {
    0: "radial_inward",
    1: "radial_outward",
    2: "tangential",
    -1: "unknown",
}

# ---------------------------------------------------------------------------
# Fix 1: Upgraded V_<domain> power-rail classification with strict sense/ctrl guards
# ---------------------------------------------------------------------------

_V_NON_PWR_PREFIX_RE = re.compile(
    r"^v_?(?:sense|det|detect|mon|monitor|fb|feedback|div|divider|adc|dac|"
    r"en|enable|pg|pgood|ok|fault|stat|status|flag|irq|int|rst|reset|"
    r"clk|pwm|comp|sw|lx|boot|bst|test|meas|read|chk|check|ctrl|ctl|sig)"
    r"(?:_|$|[0-9])",
    re.IGNORECASE,
)

_NON_PWR_TAIL_RE = re.compile(
    r"(?:_|-|/)(?:sense|det|detect|mon|monitor|fb|feedback|div|divider|adc|"
    r"en|enable|pg|pgood|fault|stat|status|flag|irq|int|rst|reset|clk|pwm|"
    r"ok|chk|check|ctrl|ctl|comp|boot|bst|meas)(?:[0-9]*)$",
    re.IGNORECASE,
)

_V_DOMAIN_PWR_RE = re.compile(
    r"(?:^|[/_.\-\s])v_(?:"
    r"imu|ana|analog|dig|digital|io|bat|batt|sys|ref|bus|mem|core|aux|rf|"
    r"mcu|cpu|fpga|sensor|led|drv|driver|logic|audio|aud|amp|dac|codec|"
    r"motor|mot|usb|ext|int|main|reg|ldo|pwr|power|vcc|vdd|rail|out|in|"
    r"hv|lv|pos|neg|cam|disp|lcd|oled|sd|eth|can|gps|gnss|lora|ble|wifi|"
    r"ser|servo|iso|buck|boost|chg|5v\d*|3v3\d*|3\.3v?|1v8\d*|1\.8v?|"
    r"2v5\d*|2\.5v?|1v2\d*|1\.2v?|1v5\d*|12v\d*|24v\d*|9v\d*|15v\d*|48v\d*"
    r")(?:_[0-9a-z]+)*(?:$|[/_.\-\s])",
    re.IGNORECASE,
)


def classify_net_v2(net_name: str) -> Tuple[bool, bool]:
    """Return (is_power, is_gnd) with Fix 1: V_<domain> power rails & sense/ctrl guards.

    Keeps anonymous nets ('$...', 'Net-(...)', 'unconnected-...') strictly (False, False).
    """
    if not net_name:
        return False, False
    raw = net_name.strip().strip('"').strip("'")
    low_raw = raw.lower()
    if (
        not raw
        or low_raw.startswith("unconnected-")
        or low_raw.startswith("net-(")
        or raw.startswith("$")
    ):
        return False, False

    tail = clean_net_name(raw)
    low = tail.lower()

    # Check GND first using v1 proven GND rules, while rejecting obvious sense signals
    is_pwr_v1, is_gnd_v1 = classify_net(raw)
    if is_gnd_v1:
        if _NON_PWR_TAIL_RE.search(low) or _V_NON_PWR_PREFIX_RE.search(low):
            return False, False
        return False, True

    # Reject sense / control / ADC / feedback / enable / PG signals explicitly
    if _V_NON_PWR_PREFIX_RE.search(low) or _NON_PWR_TAIL_RE.search(low):
        return False, False

    # Also guard 'V_<x>_SENSE' or '..._DIV_...' inside middle segments
    if re.search(r"(?:^|_)(?:sense|det|mon|fb|div|adc|pgood|fault|irq|pwm)(?:_|$)", low):
        return False, False

    if is_pwr_v1:
        return True, False

    if _V_DOMAIN_PWR_RE.search(tail):
        return True, False

    # Handle +/- rails with underscore like +V_3V3 or V_3.3
    if re.match(r"^[+-]?v_?\d+(?:\.\d+)?v?$", low):
        return True, False

    return False, False


# ---------------------------------------------------------------------------
# Structural Netlist Fingerprint (Zero-Leakage Hardware Revision / Clone Dedupe)
# ---------------------------------------------------------------------------

def _value_bucket(comp: ComponentInfo) -> str:
    """Quantize passive values into stable coarse buckets to catch rev1/rev2 clones."""
    if comp.cap_f is not None and comp.cap_f > 0:
        return f"C:{round(math.log10(comp.cap_f), 1):.1f}"
    if comp.res_ohm is not None and comp.res_ohm > 0:
        return f"R:{round(math.log10(comp.res_ohm), 1):.1f}"
    if comp.ind_h is not None and comp.ind_h > 0:
        return f"L:{round(math.log10(comp.ind_h), 1):.1f}"
    if comp.freq_hz is not None and comp.freq_hz > 0:
        return f"F:{round(math.log10(comp.freq_hz), 1):.1f}"
    val = re.sub(r"[^a-z0-9]", "", (comp.value or "").lower())[:12]
    return val or "-"


def compute_structural_fingerprint(board: BoardIR) -> str:
    """Compute SHA-1 structural netlist fingerprint per V2_SPEC.md.

    SHA-1 of sorted (category, pin_count, value_bucket) + top net-degree signature,
    preventing rev1/rev2 or copied reference designs from leaking across splits.
    """
    comp_tokens: List[str] = []
    num_ics = 0
    num_passives = 0
    for c in board.components:
        if c.dnp:
            continue
        if c.category == "IC":
            num_ics += 1
        elif c.category in ("R", "C", "L", "FB", "XTAL", "TVS"):
            num_passives += 1
        comp_tokens.append(f"{c.category}:{c.pin_count}:{_value_bucket(c)}")
    comp_tokens.sort()

    top_degs = sorted(
        (n.global_degree for n in board.nets.values() if n.global_degree >= 2),
        reverse=True,
    )[:32]
    deg_sig = ",".join(str(d) for d in top_degs)
    payload = f"{num_ics}|{num_passives}|{len(board.nets)}|{deg_sig}|" + ";".join(comp_tokens)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
