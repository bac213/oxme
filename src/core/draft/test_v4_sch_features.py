# -*- coding: utf-8 -*-
"""Unit & Cross-CAD Invariance Verification for `v4_sch_features.py`."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from v4_sch_features import (
    V4_OCCUPANCY_FEAT_DIM,
    compute_component_label_flag_occupancy,
    compute_symmetric_slot_spacing_targets,
    estimate_sheet_pin_pitch_mm,
    is_genuinely_inverted_2pin_power_v4,
    synthesize_canonical_text_bboxes,
    universal_grid_residual_v4,
    wire_segment_crosses_body_v4,
)


@dataclass
class _Pin:
    number: str
    x_mm: float
    y_mm: float
    lib_side: str = "L"
    net_name: str = ""


@dataclass
class _Comp:
    ref: str
    value: str
    body_bbox: Tuple[float, float, float, float]
    full_bbox: Tuple[float, float, float, float]
    pins: List[_Pin]
    lib_body_w_mm: float = 5.08
    lib_body_h_mm: float = 2.54
    ref_text_bbox: Optional[Tuple[float, float, float, float]] = None
    val_text_bbox: Optional[Tuple[float, float, float, float]] = None


@dataclass
class _Net:
    name: str
    pin_refs: List[Tuple[int, str]]
    is_power: bool = False
    is_gnd: bool = False
    is_neg_rail: bool = False


@dataclass
class _Pwr:
    value: str
    x_mm: float
    y_mm: float
    dir_dx: float = 0.0
    dir_dy: float = -1.0
    text_bbox: Optional[Tuple[float, float, float, float]] = None


@dataclass
class _Label:
    text: str
    x_mm: float
    y_mm: float
    rot_deg: float = 0.0
    text_bbox: Optional[Tuple[float, float, float, float]] = None


@dataclass
class _Sheet:
    components: List[_Comp]
    power_symbols: List[_Pwr] = field(default_factory=list)
    labels: List[_Label] = field(default_factory=list)


def test_canonical_text_bbox_cad_invariance() -> None:
    """KiCad (with real hand-placed text_bbox) and AD26/JLC (None) MUST produce bit-identical boxes."""
    c_kicad = _Comp(
        ref="R12", value="10k",
        body_bbox=(10.0, 10.0, 15.08, 12.54),
        full_bbox=(7.46, 10.0, 17.62, 12.54),
        pins=[_Pin("1", 7.46, 11.27, "L"), _Pin("2", 17.62, 11.27, "R")],
        ref_text_bbox=(25.0, 3.0, 29.0, 5.0),  # Hand-dragged KiCad text
        val_text_bbox=(25.0, 6.0, 30.0, 8.0),
    )
    c_jlc = _Comp(
        ref="R12", value="10k",
        body_bbox=(10.0, 10.0, 15.08, 12.54),
        full_bbox=(7.46, 10.0, 17.62, 12.54),
        pins=[_Pin("1", 7.46, 11.27, "L"), _Pin("2", 17.62, 11.27, "R")],
        ref_text_bbox=None,
        val_text_bbox=None,
    )
    sh_k = _Sheet([c_kicad], [_Pwr("+3V3", 10.0, 5.0, 0.0, -1.0, (99, 99, 100, 100))], [_Label("VREF_1V0", 17.62, 11.27)])
    sh_j = _Sheet([c_jlc], [_Pwr("+3V3", 10.0, 5.0, 0.0, -1.0, None)], [_Label("VREF_1V0", 17.62, 11.27)])

    synthesize_canonical_text_bboxes(sh_k, force_all_cads=True)
    synthesize_canonical_text_bboxes(sh_j, force_all_cads=True)

    assert c_kicad.ref_text_bbox == c_jlc.ref_text_bbox, (c_kicad.ref_text_bbox, c_jlc.ref_text_bbox)
    assert c_kicad.val_text_bbox == c_jlc.val_text_bbox
    assert sh_k.power_symbols[0].text_bbox == sh_j.power_symbols[0].text_bbox
    assert sh_k.labels[0].text_bbox == sh_j.labels[0].text_bbox


def test_label_and_flag_occupancy_sensitivity() -> None:
    """0402 resistor with wide `VREF_1V0` + `+3V3_ANALOG` must show much larger occupancy than bare unlabeled resistor."""
    r_bare = _Comp("R1", "10k", (0, 0, 5.08, 2.54), (-2.54, 0, 7.62, 2.54), [_Pin("1", -2.54, 1.27, "L"), _Pin("2", 7.62, 1.27, "R")], 5.08, 2.54)
    r_wide = _Comp("R2", "10k", (0, 0, 5.08, 2.54), (-2.54, 0, 7.62, 2.54), [_Pin("1", -2.54, 1.27, "L"), _Pin("2", 7.62, 1.27, "R")], 5.08, 2.54)
    nets = [
        _Net("Net-(R1-Pad1)", [(0, "1")]),
        _Net("Net-(R1-Pad2)", [(0, "2")]),
        _Net("H_SENSE_ISO_P", [(1, "1")]),
        _Net("+3V3_ANALOG", [(1, "2")], is_power=True),
    ]
    occ = compute_component_label_flag_occupancy([r_bare, r_wide], nets)
    assert occ.shape == (2, V4_OCCUPANCY_FEAT_DIM)
    assert occ[0, 4] == 0.0 and occ[0, 5] == 0.0, f"Bare resistor should have 0 label/pwr occ: {occ[0]}"
    assert occ[1, 0] > 0.60, f"L-side H_SENSE_ISO_P width should be large: {occ[1]}"
    assert occ[1, 4] == occ[1, 0]
    assert occ[1, 5] > 0.50, f"+3V3_ANALOG power flag occ should be >0.5: {occ[1]}"
    assert occ[1, 7] > occ[0, 7] + 0.35, f"Effective footprint expansion must reflect wide label+flag: {occ[:, 7]}"


def test_symmetric_slot_spacing_and_wide_corridor() -> None:
    """Targets must be identical for KiCad vs JLC (independent of hand-dragged text_bbox) and preserve >20.32mm corridors."""
    a_k = _Comp("R1", "1k", (0, 0, 5, 2.5), (0, 0, 5, 2.5), [_Pin("1", 0, 1.25), _Pin("2", 5, 1.25)], ref_text_bbox=(0, 0, 20, 2))
    b_k = _Comp("R2", "1k", (30.4, 0, 35.4, 2.5), (30.4, 0, 35.4, 2.5), [_Pin("1", 30.4, 1.25), _Pin("2", 35.4, 1.25)])
    a_j = _Comp("R1", "1k", (0, 0, 5, 2.5), (0, 0, 5, 2.5), [_Pin("1", 0, 1.25), _Pin("2", 5, 1.25)], ref_text_bbox=None)
    b_j = _Comp("R2", "1k", (30.4, 0, 35.4, 2.5), (30.4, 0, 35.4, 2.5), [_Pin("1", 30.4, 1.25), _Pin("2", 35.4, 1.25)])

    tk = compute_symmetric_slot_spacing_targets([a_k, b_k], max_grids=12.0)
    tj = compute_symmetric_slot_spacing_targets([a_j, b_j], max_grids=12.0)
    assert np.allclose(tk, tj), f"KiCad vs JLC slot targets diverged: {tk} vs {tj}"
    # Gap is 25.4mm = 10 grids -> 10/12 = 0.8333 (would have clipped to 1.0 under old 8-grid ceiling!)
    assert 0.82 < tk[0, 0] < 0.85, f"Expected ~0.833 for 25.4mm gap: {tk[0, 0]}"


def test_cad_invariant_critic_helpers() -> None:
    """Verify pin-entry wtb fix, 10-mil grid invariance, scale normalization, and inverted 2-pin check."""
    body = (10.0, 10.0, 30.0, 30.0)
    pins = [(10.2, 15.0), (29.8, 15.0)]
    # Legitimate wire ending on slightly-inside AD26 pin tip MUST NOT be flagged as wire-through-body
    assert not wire_segment_crosses_body_v4(0.0, 15.0, 10.2, 15.0, body, pins)
    # Unrelated wire slicing straight through the middle of the body MUST be flagged
    assert wire_segment_crosses_body_v4(0.0, 20.0, 40.0, 20.0, body, pins)

    # Both KiCad 1.27mm and AD26/JLC 0.254mm (10-mil) snapped coordinates yield ~0 residual!
    assert universal_grid_residual_v4(12.70, 25.40) < 1e-6
    assert universal_grid_residual_v4(10.16, 20.574) < 1e-6  # 400 mil, 810 mil -> 0 residual!

    # Inverted 2-pin cap (GND at y=10 TOP, +3V3 at y=20 BOTTOM in Y-down mm) -> 1.0
    net_map = {"+3V3": _Net("+3V3", [], is_power=True), "GND": _Net("GND", [], is_gnd=True)}
    inv_pins = [_Pin("1", 10.0, 20.0, "B", "+3V3"), _Pin("2", 10.0, 10.0, "T", "GND")]
    ok_pins = [_Pin("1", 10.0, 10.0, "T", "+3V3"), _Pin("2", 10.0, 20.0, "B", "GND")]
    horiz_pins = [_Pin("1", 10.0, 15.0, "L", "+3V3"), _Pin("2", 20.0, 15.0, "R", "GND")]
    assert is_genuinely_inverted_2pin_power_v4(inv_pins, net_map) == 1.0
    assert is_genuinely_inverted_2pin_power_v4(ok_pins, net_map) == 0.0
    assert is_genuinely_inverted_2pin_power_v4(horiz_pins, net_map) == 0.0

    # Sheet pin pitch normalization detects AD26 1.6x wider pitch cleanly
    ic_kicad = _Comp("U1", "MCU", (0, 0, 20, 20), (0, 0, 20, 20), [_Pin(str(i), 0.0, i * 2.54) for i in range(6)])
    ic_ad26 = _Comp("U1", "MCU", (0, 0, 32, 32), (0, 0, 32, 32), [_Pin(str(i), 0.0, i * 3.81) for i in range(6)])
    assert abs(estimate_sheet_pin_pitch_mm([ic_kicad]) - 2.54) < 0.05
    assert abs(estimate_sheet_pin_pitch_mm([ic_ad26]) - 3.81) < 0.05


if __name__ == "__main__":
    test_canonical_text_bbox_cad_invariance()
    test_label_and_flag_occupancy_sensitivity()
    test_symmetric_slot_spacing_and_wide_corridor()
    test_cad_invariant_critic_helpers()
    print("ALL v4_sch_features TESTS PASSED!", flush=True)
