"""Platform-independent Schematic Layout & Critic Schema (KiCad / EasyEDA Pro universal).

Defines:
- Component categories, universal power/GND/negative-rail net classification
- Symbol-agnostic Pin-Axis Intent classes (5) + polarity flip (2) + mirror (1)
- Net connection policy classes (3): direct_wire, net_label, local_power_flag
- 6 schematic readability defect modes for SchCriticGNN
- Fixed tensor dimensions for pure-standard ONNX opset 17 export
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, List, Optional, Tuple

# 12 schematic component categories
SCH_CATEGORIES: Tuple[str, ...] = (
    "IC",
    "R",
    "C",
    "L",
    "FB",
    "XTAL",
    "TVS",
    "D",
    "Q",
    "CONN",
    "SW",
    "OTHER",
)
SCH_CAT_TO_IDX = {c: i for i, c in enumerate(SCH_CATEGORIES)}
NUM_SCH_CATEGORIES = len(SCH_CATEGORIES)

# Head 3: Symbol-agnostic Pin-Axis Intent (5 classes)
PIN_AXIS_CLASSES: Tuple[str, ...] = (
    "horizontal_signal_flow",
    "vertical_to_power_up",
    "vertical_to_gnd_down",
    "bridge_between_pins",
    "vertical_signal_flow",
)
PIN_AXIS_TO_IDX = {c: i for i, c in enumerate(PIN_AXIS_CLASSES)}
NUM_PIN_AXIS = len(PIN_AXIS_CLASSES)

# Head 4: Net connection policy (3 classes)
NET_POLICY_CLASSES: Tuple[str, ...] = (
    "direct_wire",
    "net_label",
    "local_power_flag",
)
NET_POLICY_TO_IDX = {c: i for i, c in enumerate(NET_POLICY_CLASSES)}
NUM_NET_POLICIES = len(NET_POLICY_CLASSES)

# Head 5: Peripheral attach side (4 classes: L, R, T, B)
ATTACH_SIDES: Tuple[str, ...] = ("L", "R", "T", "B")
ATTACH_SIDE_TO_IDX = {s: i for i, s in enumerate(ATTACH_SIDES)}

# Model 2 (SchCriticGNN): 6 schematic-specific readability defect modes
CRITIC_DEFECT_MODES: Tuple[str, ...] = (
    "power_gnd_inverted",
    "signal_backflow",
    "torn_wire_vs_label",
    "wire_through_body_or_4way_cross",
    "label_text_or_flag_collision",
    "symmetry_or_alignment_broken",
)
CRITIC_DEFECT_TO_IDX = {m: i for i, m in enumerate(CRITIC_DEFECT_MODES)}
NUM_CRITIC_DEFECTS = len(CRITIC_DEFECT_MODES)

# Fixed ONNX contract dimensions for SchLayoutGPS
SCH_NODE_FEAT_DIM: int = 44
SCH_PIN_SIDE_DIM: int = 12
SCH_NUM_RELATIONS: int = 8
SCH_HIDDEN_DIM: int = 128
SCH_BLOCK_EMB_DIM: int = 32
SCH_PIN_AXIS_OUT_DIM: int = 8  # 5 axis_intent + 2 polarity_flip + 1 suggest_mirror_x
SCH_SLOT_PRIOR_DIM: int = 8    # 4 attach_side + dist_grid_x + dist_grid_y + spacing_x + spacing_y

# Fixed ONNX contract dimensions for SchCriticGNN
CRITIC_NODE_FEAT_DIM: int = 36
CRITIC_NUM_RELATIONS: int = 5  # 0: wire_conn, 1: label_conn, 2: spatial_knn, 3: crossing_or_overlap, 4: same_block_or_rail
CRITIC_HIDDEN_DIM: int = 128

# Standard KiCad / EasyEDA schematic grid (100 mil = 2.54 mm)
SCH_GRID_MM: float = 2.54


# ---------------------------------------------------------------------------
# Universal Net Classification (Positive Power / GND / Negative Rail / Signal)
# ---------------------------------------------------------------------------

_GND_EXACT = {
    "gnd", "agnd", "dgnd", "pgnd", "sgnd", "cgnd", "egnd", "fgnd", "hgnd", "lgnd",
    "vss", "avss", "dvss", "pvss", "gnda", "gndd", "gndp", "gnds", "gnd_a", "gnd_d",
    "gnd_p", "gnd_iso", "gnd_pwr", "gnd_ref", "gnd_earth", "earth", "chassis",
    "0v", "0v0", "com", "gnd1", "gnd2", "gnd3", "gnd_usb", "gnd_audio", "gnd_ana",
    "gnd_dig", "vssa", "vssd", "vss_a", "vss_d", "gnd_hv", "gnd_lv", "gnd_sys",
    "gnd_bat", "bat-", "vbat-", "vin-", "vout-", "pgnd1", "pgnd2", "gndpwr",
}

_GND_RE = re.compile(
    r"(^|[/_.\-\s])(gnd|agnd|dgnd|pgnd|sgnd|vss|avss|dvss|pvss|vssa|vssd|earth|chassis|0v)([0-9a-z]*$|[/_.\-\s])",
    re.IGNORECASE,
)

_NEG_RAIL_RE = re.compile(
    r"(^|[/_.\s])(\-[0-9]+(\.[0-9]+)?v[0-9a-z]*|vee[0-9a-z]*|avee[0-9a-z]*|vneg[0-9a-z]*|\-vcc|\-vdd)($|[/_.\s])",
    re.IGNORECASE,
)

_PWR_RE = re.compile(
    r"(^|[/_.\-\s])("
    r"vcc[0-9a-z]*|vdd[0-9a-z]*|avdd[0-9a-z]*|dvdd[0-9a-z]*|pvdd[0-9a-z]*|iovdd[0-9a-z]*|"
    r"avcc[0-9a-z]*|dvcc[0-9a-z]*|vdda[0-9a-z]*|vddd[0-9a-z]*|vddio[0-9a-z]*|vddcore[0-9a-z]*|"
    r"vbat[0-9a-z]*|batt[0-9a-z]*|bat\+|vbus[0-9a-z]*|vin[0-9a-z]*|vout[0-9a-z]*|vsys[0-9a-z]*|vreg[0-9a-z]*|"
    r"vref[0-9a-z]*|vcca[0-9a-z]*|vccb[0-9a-z]*|vcore[0-9a-z]*|vaux[0-9a-z]*|vusb[0-9a-z]*|"
    r"vled[0-9a-z]*|vmot[0-9a-z]*|vdrv[0-9a-z]*|vpp|vee|avss_n|"
    r"pwr[0-9a-z]*|power[0-9a-z]*|rail[0-9a-z]*|5v[0-9a-z]*|3v3[0-9a-z]*|3\.3v[0-9a-z]*|"
    r"1v8[0-9a-z]*|1\.8v[0-9a-z]*|2v5[0-9a-z]*|2\.5v[0-9a-z]*|1v2[0-9a-z]*|1\.2v[0-9a-z]*|"
    r"1v5[0-9a-z]*|12v[0-9a-z]*|24v[0-9a-z]*|9v[0-9a-z]*|15v[0-9a-z]*|48v[0-9a-z]*|"
    r"a3v3|d3v3|a5v|d5v|\+[0-9]+(\.[0-9]+)?v[0-9a-z]*|\-[0-9]+(\.[0-9]+)?v[0-9a-z]*|"
    r"\+3v3[0-9a-z]*|\+5v[0-9a-z]*|\+12v[0-9a-z]*|\+1v8[0-9a-z]*|\+2v5[0-9a-z]*|"
    r"\-5v[0-9a-z]*|\-12v[0-9a-z]*|\-15v[0-9a-z]*"
    r")($|[/_.\-\s])",
    re.IGNORECASE,
)

_NON_PWR_SIGNAL_RE = re.compile(
    r"(det|sense|en|enable|pg|pgood|ok|fault|stat|flag|irq|int|rst|reset|clk|scl|sda|mosi|miso|tx|rx|pwm|adc|dac|led|btn|sw$|sw_|lx$|boot|bst)",
    re.IGNORECASE,
)


def clean_net_name(name: str) -> str:
    """Strip KiCad hierarchical prefix like '/Power/+3V3' -> '+3V3'."""
    if not name:
        return ""
    s = name.strip().strip('"').strip("'")
    if "/" in s:
        tail = s.rsplit("/", 1)[-1]
        if tail:
            return tail
    return s


def classify_net(net_name: str) -> Tuple[bool, bool, bool]:
    """Return (is_power, is_gnd, is_neg_rail) from universal net name."""
    if not net_name:
        return False, False, False
    raw = net_name.strip().strip('"')
    if not raw or raw.lower().startswith("unconnected-") or raw.lower().startswith("net-("):
        return False, False, False
    if raw.startswith("$"):
        return False, False, False

    tail = clean_net_name(raw)
    low = tail.lower()
    if low == "pwr_flag":
        return False, False, False

    if low in _GND_EXACT or _GND_RE.search(tail):
        return False, True, False

    if _NEG_RAIL_RE.search(tail):
        if not _NON_PWR_SIGNAL_RE.search(tail):
            return True, False, True

    if re.match(r"^[+-]\d+(\.\d+)?v", low) or re.match(r"^[+-]\dv\d", low) or re.match(r"^\+?batt?\d*$", low):
        if not _NON_PWR_SIGNAL_RE.search(tail):
            is_neg = low.startswith("-")
            return True, False, is_neg

    if _PWR_RE.search(tail):
        if _NON_PWR_SIGNAL_RE.search(tail):
            if re.search(r"(_en|_pg|_det|_fault|_stat|_sense|_ok|_irq|_rst|_clk|_pwm|_led)$", low):
                return False, False, False
        return True, False, False

    return False, False, False


def classify_sch_component(ref: str, value: str, lib_id: str, pin_count: int) -> str:
    """Classify a schematic symbol into 12 universal categories."""
    r = ref.strip().upper()
    v = value.strip().upper()
    lid = lib_id.strip().upper()

    if r.startswith("FB") or "FERRITE" in lid or "BEAD" in lid or "FB" in lid.split(":")[-1][:4]:
        if r.startswith(("FB", "L", "B")):
            return "FB"
    if r.startswith(("Y", "X")) and not r.startswith("XFR"):
        if "XTAL" in lid or "CRYSTAL" in lid or "OSC" in lid or "RESONATOR" in lid or r.startswith("Y"):
            return "XTAL"
    if "CRYSTAL" in lid or "XTAL" in lid:
        return "XTAL"
    if "TVS" in lid or "ESD" in lid or r.startswith("TVS"):
        return "TVS"
    if r.startswith("R") and not r.startswith("REF"):
        return "R"
    if r.startswith("C") and not r.startswith("CN"):
        return "C"
    if r.startswith("L") and not r.startswith("LED"):
        return "L"
    if r.startswith("D") or r.startswith("LED"):
        if "TVS" in v or "ESD" in v or "PESD" in v or "USBLC" in v or "TPD" in v:
            return "TVS"
        return "D"
    if r.startswith("Q") or "MOSFET" in lid or "TRANSISTOR" in lid or "BJT" in lid:
        return "Q"
    if r.startswith(("J", "P", "CN", "CON", "X")) or "CONN" in lid or "USB" in lid or "HEADER" in lid:
        if r.startswith(("J", "P", "CN", "CON")) or "CONN" in lid or "HEADER" in lid:
            return "CONN"
    if r.startswith(("SW", "S", "BT", "K")) and ("SW" in lid or "SWITCH" in lid or "BUTTON" in lid or r.startswith("SW")):
        return "SW"
    if r.startswith("U") or r.startswith("IC") or pin_count >= 5:
        if "CONN" in lid or "HEADER" in lid:
            return "CONN"
        return "IC"
    if "DEVICE:R" in lid or lid.endswith(":R"):
        return "R"
    if "DEVICE:C" in lid or lid.endswith(":C"):
        return "C"
    if "DEVICE:L" in lid or lid.endswith(":L"):
        return "L"
    if pin_count >= 4:
        return "IC"
    return "OTHER"


_SI_MULT = {
    "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
    "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6, "meg": 1e6, "G": 1e9,
}

_VAL_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(p|n|u|µ|μ|m|k|K|M|meg|G)?\s*(ohm|Ω|R|F|H)?", re.IGNORECASE)
_RKM_RE = re.compile(r"^([0-9]+)([rRkKmMuUnNpP])([0-9]*)$")


def parse_sch_value_features(category: str, value: str) -> Tuple[float, float, float]:
    """Return (has_val, log_val_norm, val_kind_norm) invariant to symbol orientation."""
    v = value.strip()
    if not v or v in ("~", "DNP", "NC"):
        return 0.0, 0.0, 0.0

    # Handle 4k7 / 10R / 1u2 style
    mr = _RKM_RE.match(v)
    if mr and category in ("R", "C", "L"):
        a, sym, b = mr.groups()
        num = float(f"{a}.{b}" if b else a)
        mult = _SI_MULT.get(sym, 1.0)
        if sym in ("r", "R"):
            mult = 1.0
        val = num * mult
        if category == "C" and sym in ("p", "n", "u", "P", "N", "U"):
            pass
        if val > 0:
            lv = math.log10(val)
            return 1.0, max(-1.0, min(1.0, lv / 12.0)), 0.25 if category == "R" else (0.5 if category == "C" else 0.75)

    m = _VAL_RE.search(v)
    if m and category in ("R", "C", "L", "FB"):
        num = float(m.group(1))
        pref = m.group(2) or ""
        unit = (m.group(3) or "").lower()
        mult = _SI_MULT.get(pref, 1.0)
        if category == "C" and pref == "" and unit == "f":
            mult = 1.0
        elif category == "C" and pref == "" and num >= 1.0:
            # Bare number on cap often means pF or uF; keep mild normalization
            mult = 1e-6
        val = num * mult
        if val > 0:
            lv = math.log10(val)
            kind = 0.25 if category == "R" else (0.5 if category == "C" else 0.75)
            return 1.0, max(-1.0, min(1.0, lv / 12.0)), kind

    return 0.0, 0.0, 0.0


def is_polarized_component(category: str, value: str, lib_id: str) -> bool:
    if category in ("D", "Q", "IC"):
        return True
    lid = lib_id.upper()
    v = value.upper()
    if category == "C" and ("CP" in lid or "POL" in lid or "ELEC" in lid or "TANT" in lid or "+" in v):
        return True
    return False


_BUS_PROTO_RE = re.compile(
    r"(sda|scl|mosi|miso|sck|sclk|nss|cs|spi|i2c|uart|tx|rx|usb|dp|dm|d\+|d\-|"
    r"can|rs485|eth|rgmii|rmii|mdio|hdmi|mipi|lvds|gpio|pa\d|pb\d|pc\d|pd\d|pe\d|"
    r"clk|clock|xtal|osc|rst|reset|nrst|boot|swdio|swclk|jtag|tdo|tdi|tms|tck|"
    r"pwm|adc|dac|irq|int|en$|enable|pgood|fault|led)",
    re.IGNORECASE,
)


def is_explicit_net_name(net_name: str) -> bool:
    """Return True if designer explicitly named the net (vs auto Net-(...) or $N)."""
    if not net_name:
        return False
    s = net_name.strip()
    if not s or s.startswith("$"):
        return False
    low = s.lower()
    if low.startswith(("net-(", "unconnected-")):
        return False
    return True


def is_bus_protocol_net(net_name: str) -> bool:
    """Return True if explicit net name represents an I/O, bus, or control signal."""
    if not is_explicit_net_name(net_name):
        return False
    return bool(_BUS_PROTO_RE.search(clean_net_name(net_name)))


def iter_node_budget_chunks(
    items: List[Any],
    len_fn: Callable[[Any], int],
    max_items: int,
    max_nodes: int,
    rng: Optional[Any] = None,
) -> List[List[Any]]:
    """Bucket graphs/pairs by node count into node-budgeted batches to prevent O(N_max^2) padding bloat."""
    if not items:
        return []
    indices = rng.permutation(len(items)).tolist() if rng is not None else list(range(len(items)))
    chunks: List[List[Any]] = []
    macro = max(64, max_items * 8)
    for start in range(0, len(indices), macro):
        sub = indices[start : start + macro]
        sub.sort(key=lambda idx: int(len_fn(items[idx])))
        cur_chunk: List[Any] = []
        cur_nodes = 0
        for idx in sub:
            it = items[idx]
            n_it = int(len_fn(it))
            if cur_chunk and (len(cur_chunk) >= max_items or cur_nodes + n_it > max_nodes):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_nodes = 0
            cur_chunk.append(it)
            cur_nodes += n_it
        if cur_chunk:
            chunks.append(cur_chunk)
    if rng is not None and len(chunks) > 1:
        order = rng.permutation(len(chunks))
        chunks = [chunks[int(k)] for k in order]
    return chunks
