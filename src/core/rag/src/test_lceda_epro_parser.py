#!/usr/bin/env python3
"""Automated regression test for parse_lceda_epro.py (both .epro2 and classic .epro)."""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_lceda_epro import parse_lceda_archive  # noqa: E402


def test_real_epro2_if_present() -> None:
    sample = Path(r"E:\rwkk\release\agent\migration-staging\files\6699项目_d60d572d.epro2")
    if not sample.exists():
        print("[SKIP] local real .epro2 sample not present")
        return
    ir = parse_lceda_archive(sample)
    assert ir["source_format"] == "lceda_epro2"
    assert ir["metrics"]["sheet_count"] >= 1
    assert ir["metrics"]["bom_component_count"] >= 100
    assert ir["metrics"]["lcsc_bom_coverage"] >= 0.70
    assert ir["curation"]["pass_curation"] is True
    print(f"[PASS] real .epro2: bom={ir['metrics']['bom_component_count']} lcsc={ir['metrics']['lcsc_bom_coverage']:.1%} score={ir['curation']['quality_score']}")


def test_classic_epro_good_and_bad() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Good classic .epro
        good = root / "good_stm32.epro"
        devs = {
            f"d{i}": {
                "attributes": {
                    "Name": f"PART{i}",
                    "Manufacturer Part": f"MPN_{i}",
                    "Supplier Part": f"C{200000 + i}",
                    "Value": "STM32G431" if i == 0 else "100nF",
                    "Footprint Name": "LQFP-48" if i == 0 else "C0402",
                }
            }
            for i in range(16)
        }
        esch = []
        for i in range(16):
            ref = f"U{i+1}" if i < 2 else f"C{i}"
            esch.append(json.dumps(["COMPONENT", f"c{i}", f"PART{i}", i * 40, 0, 0]))
            esch.append(json.dumps(["ATTR", f"ar{i}", f"c{i}", "Designator", ref]))
            esch.append(json.dumps(["ATTR", f"ad{i}", f"c{i}", "Device", f"d{i}"]))
        for i in range(15):
            esch.append(json.dumps(["WIRE", f"w{i}", 0, 0, 10, 0]))
        for nm in ("GND", "3V3", "5V", "USB_DP", "USB_DM", "CAN_TX", "CAN_RX", "SWDIO"):
            esch.append(json.dumps(["NETLABEL", f"nl_{nm}", nm]))
        with zipfile.ZipFile(good, "w") as z:
            z.writestr("project.json", json.dumps({"config": {"title": "Good_STM32"}, "editorVersion": "2.2.4", "devices": devs}))
            z.writestr("SHEET/main.esch", "\n".join(esch))
            z.writestr("PCB/board.epcb", "\n".join([json.dumps(["NET", "GND"]), json.dumps(["NET", "3V3"]), json.dumps(["VIA", 1])]))

        ir_good = parse_lceda_archive(good)
        assert ir_good["source_format"] == "lceda_epro"
        assert ir_good["metrics"]["lcsc_bom_coverage"] == 1.0
        assert ir_good["curation"]["pass_curation"] is True
        print(f"[PASS] classic .epro good: score={ir_good['curation']['quality_score']}")

        # Bad homework .epro (must be rejected)
        bad = root / "homework.epro"
        bad_esch = [
            json.dumps(["COMPONENT", "c0", "R", 0, 0, 0]),
            json.dumps(["ATTR", "a0", "c0", "Designator", "R1"]),
        ]
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("project.json", json.dumps({"config": {"title": "Bad"}, "devices": {}}))
            z.writestr("SHEET/s1.esch", "\n".join(bad_esch))
        ir_bad = parse_lceda_archive(bad)
        assert ir_bad["curation"]["pass_curation"] is False
        assert len(ir_bad["curation"]["reject_reasons"]) >= 4
        print(f"[PASS] classic .epro homework rejected: {ir_bad['curation']['reject_reasons']}")


if __name__ == "__main__":
    test_real_epro2_if_present()
    test_classic_epro_good_and_bad()
    print("ALL_LCEDA_EPRO_TESTS_PASSED")
