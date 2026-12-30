"""v2.1 Targeted Incremental Collector (+1,500 high-value Audio / Diff-Pair / RF / Schematic boards).

Strict Guarantees:
- Keeps existing v2_val (600 boards / 371 repos) and v2_test (600 boards / 372 repos, incl. all v1_test_68)
  100% FROZEN and LOCKED OUT (repos, SHA-256, and structural fingerprints).
- Locks LukeVassallo/RL_PCB (9 boards) as well.
- Appends all newly collected boards strictly into v2_train in data/splits_v2.json and data/manifest_v2.json.
- Prioritizes co-located .kicad_sch-matched boards (>= 60% RefDes match) and high-value
  Audio Codec, High-Speed Differential (USB/ETH/HDMI/MIPI/CAN/FPGA), and RF/SDR/GNSS designs.
- Zero 3D/media bloat; atomic checkpoints every 50 boards.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from .collect_boards_v2 import (
    ALLOWED_SPDX_V2,
    LAB_ROOT,
    RateLimitedClient,
    discover_pcb_and_sch_in_repo,
    evaluate_candidate_board,
    get_gh_token,
    make_session,
    save_sch_bundle,
    search_code_pcb_bucket,
    search_query_adaptive,
)
from .kicad_parser_v2 import parse_kicad_pcb_v2
from .schema_v2 import compute_structural_fingerprint
from .status_v2 import update_status_v2


# Targeted Code Search keywords directly inside .kicad_pcb files (guaranteed real KiCad boards!)
TARGETED_CODE_QUERIES: List[Tuple[str, str, int, int]] = [
    # Audio Codec / DAC / ADC / Synth (boosts audio_codec template pool & differential audio!)
    ("audio_codec", "PCM51", 25_000, 12_000_000),
    ("audio_codec", "WM89", 25_000, 12_000_000),
    ("audio_codec", "TLV320", 25_000, 12_000_000),
    ("audio_codec", "CS43", 25_000, 12_000_000),
    ("audio_codec", "CS42", 25_000, 12_000_000),
    ("audio_codec", "ADAU", 25_000, 12_000_000),
    ("audio_codec", "AK44", 25_000, 12_000_000),
    ("audio_codec", "AK55", 25_000, 12_000_000),
    ("audio_codec", "ES90", 25_000, 12_000_000),
    ("audio_codec", "MAX98", 25_000, 12_000_000),
    ("audio_codec", "OPA16", 25_000, 12_000_000),
    ("audio_codec", "TPA3", 25_000, 12_000_000),
    # High-Speed Differential & Interfaces (boosts diff_pair_leg & diff_bridge_cap!)
    ("usb_esd", "FT232H", 35_000, 12_000_000),
    ("usb_esd", "LAN87", 45_000, 12_000_000),
    ("usb_esd", "W5500", 40_000, 12_000_000),
    ("usb_esd", "TUSB", 45_000, 12_000_000),
    ("usb_esd", "USB33", 45_000, 12_000_000),
    ("usb_esd", "USBLC6", 35_000, 12_000_000),
    ("usb_esd", "TJA105", 35_000, 12_000_000),
    ("usb_esd", "SN65HVD", 35_000, 12_000_000),
    ("usb_esd", "HDMI", 60_000, 12_000_000),
    ("usb_esd", "MIPI", 60_000, 12_000_000),
    ("usb_esd", "LVDS", 60_000, 12_000_000),
    ("mcu_xtal", "ECP5", 80_000, 12_000_000),
    ("mcu_xtal", "STM32H7", 70_000, 12_000_000),
    ("mcu_xtal", "STM32F4", 50_000, 12_000_000),
    ("mcu_xtal", "RP2040", 40_000, 12_000_000),
    # RF / SDR / LoRa / GNSS
    ("rf_sdr", "SX126", 35_000, 12_000_000),
    ("rf_sdr", "SX127", 35_000, 12_000_000),
    ("rf_sdr", "nRF52840", 40_000, 12_000_000),
    ("rf_sdr", "ESP32-S3", 45_000, 12_000_000),
    ("rf_sdr", "NEO-M", 40_000, 12_000_000),
    # Power / FOC / BMS / Sensor
    ("dcdc_power", "DRV83", 45_000, 12_000_000),
    ("dcdc_power", "TPS54", 40_000, 12_000_000),
    ("dcdc_power", "BQ25", 40_000, 12_000_000),
    ("sensor_imu", "ICM-426", 35_000, 12_000_000),
    ("sensor_imu", "BMI270", 35_000, 12_000_000),
]

TARGETED_REPO_QUERIES: List[Tuple[str, str]] = [
    ("audio_codec", "kicad eurorack"),
    ("audio_codec", "kicad synthesizer"),
    ("audio_codec", "kicad audio dac"),
    ("audio_codec", "kicad audio codec"),
    ("audio_codec", "kicad amplifier"),
    ("usb_esd", "kicad ethernet"),
    ("usb_esd", "kicad hdmi"),
    ("usb_esd", "kicad can bus"),
    ("usb_esd", "kicad usb-c pd"),
    ("mcu_xtal", "kicad fpga"),
    ("mcu_xtal", "kicad stm32h7"),
    ("mcu_xtal", "kicad cm4"),
    ("rf_sdr", "kicad lora"),
    ("rf_sdr", "kicad sdr"),
    ("rf_sdr", "kicad gnss"),
    ("dcdc_power", "kicad bldc foc"),
    ("dcdc_power", "kicad bms"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.1 Targeted incremental collector into v2_train.")
    parser.add_argument("--add-target", type=int, default=1500, help="Number of NEW boards to add to v2_train")
    parser.add_argument("--max-per-repo", type=int, default=6)
    parser.add_argument("--max-per-org", type=int, default=30)
    parser.add_argument("--tree-workers", type=int, default=10)
    parser.add_argument("--dl-workers", type=int, default=12)
    parser.add_argument("--sch-only-ratio", type=float, default=0.75, help="Prefer sch-matched; keep non-sch only if rich")
    args = parser.parse_args()

    raw_v2_dir = LAB_ROOT / "data" / "raw_v2"
    manifest_v2_path = LAB_ROOT / "data" / "manifest_v2.json"
    splits_v2_path = LAB_ROOT / "data" / "splits_v2.json"
    crawl_state_path = LAB_ROOT / "data" / "crawl_state_v2.json"

    manifest = json.loads(manifest_v2_path.read_text(encoding="utf-8"))
    splits = json.loads(splits_v2_path.read_text(encoding="utf-8"))
    crawl_state = json.loads(crawl_state_path.read_text(encoding="utf-8")) if crawl_state_path.exists() else {}

    accepted: List[Dict[str, Any]] = list(manifest["boards"])
    start_count = len(accepted)
    target_total = start_count + args.add_target

    # Strictly freeze val & test repos/boards + RL_PCB so ZERO leakage can occur
    val_board_ids = set(splits["board_splits"]["val"])
    test_board_ids = set(splits["board_splits"]["test"])
    val_repos = {r.lower() for r in splits["repo_splits"]["val"]}
    test_repos = {r.lower() for r in splits["repo_splits"]["test"]}
    locked_repos: Set[str] = val_repos | test_repos | {"lukevassallo/rl_pcb"}

    seen_ids: Set[str] = {b["board_id"] for b in accepted}
    seen_sha: Set[str] = {b["sha256"] for b in accepted}
    seen_fp: Set[str] = {b["struct_fingerprint"] for b in accepted}
    seen_repo_cnt: Counter = Counter(b["repo"].lower() for b in accepted)
    seen_org_cnt: Counter = Counter(b["org"].lower() for b in accepted)

    locked_shas: Set[str] = set(seen_sha)
    locked_fps: Set[str] = set(seen_fp)

    rl_dir = LAB_ROOT / "data" / "external_val" / "rl_pcb"
    for p in sorted(rl_dir.glob("*.kicad_pcb")):
        raw_b = p.read_bytes()
        locked_shas.add(hashlib.sha256(raw_b).hexdigest())
        b = parse_kicad_pcb_v2(p, p.stem)
        locked_fps.add(compute_structural_fingerprint(b))

    repo_pool: Dict[str, Dict[str, Any]] = dict(crawl_state.get("repo_pool") or {})
    inspected_repos: Set[str] = set(crawl_state.get("inspected_repos") or [])
    completed_queries: Set[str] = set(crawl_state.get("completed_queries") or [])

    print(
        f"[v2.1 crawl] Starting at {start_count} boards (sch={sum(1 for b in accepted if b.get('sch_matched'))}) "
        f"-> target {target_total} (+{args.add_target} into train only; val={len(val_board_ids)} & test={len(test_board_ids)} FROZEN)",
        flush=True,
    )

    token = get_gh_token()
    client = RateLimitedClient(
        api_session=make_session(token=token, pool_size=32),
        raw_session=make_session(token=None, pool_size=32),
    )

    def _save_all() -> None:
        n_sch = sum(1 for b in accepted if b.get("sch_matched"))
        lic_dist = Counter(r["license_spdx"] for r in accepted)
        dom_dist = Counter(tag for r in accepted for tag in r.get("domain_tags", []))
        m_payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_boards": len(accepted),
            "sch_matched_boards": n_sch,
            "unique_repos": len({r["repo"].lower() for r in accepted}),
            "unique_orgs": len({r["org"] for r in accepted}),
            "license_distribution": dict(lic_dist),
            "domain_tag_distribution": dict(dom_dist),
            "boards": accepted,
        }
        tmp_m = manifest_v2_path.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(m_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_m, manifest_v2_path)

        # Update splits_v2.json strictly appending new boards to train (val & test untouched!)
        train_ids = [b["board_id"] for b in accepted if b["board_id"] not in val_board_ids and b["board_id"] not in test_board_ids]
        train_repos = sorted({b["repo"] for b in accepted if b["board_id"] not in val_board_ids and b["board_id"] not in test_board_ids})
        splits["total_boards"] = len(accepted)
        splits["total_repos"] = len({b["repo"].lower() for b in accepted})
        splits["split_board_counts"]["train"] = len(train_ids)
        splits["split_repo_counts"]["train"] = len(train_repos)
        splits["board_splits"]["train"] = train_ids
        splits["repo_splits"]["train"] = train_repos
        tmp_s = splits_v2_path.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_s, splits_v2_path)

        cs_payload = {
            "completed_queries": sorted(completed_queries),
            "inspected_repos": sorted(inspected_repos),
            "repo_pool": repo_pool,
        }
        tmp_c = crawl_state_path.with_suffix(".json.tmp")
        tmp_c.write_text(json.dumps(cs_payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_c, crawl_state_path)

        update_status_v2(
            stage="P1_v21_targeted_crawl",
            boards_collected=len(accepted),
            sch_matched=n_sch,
            current_exp="targeted_audio_diff_rf_sch",
            metrics_snapshot={
                "target": target_total,
                "added": len(accepted) - start_count,
                "sch_matched": n_sch,
                "unique_repos": m_payload["unique_repos"],
            },
        )

    rng = random.Random(2026)
    t0 = time.time()

    def _inspect_and_collect_batch(tag_label: str) -> int:
        cand_repos = [
            r for r in repo_pool.values()
            if r["full_name"].lower() not in inspected_repos
            and r["full_name"].lower() not in locked_repos
            and ((r.get("license") or {}).get("spdx_id") in ALLOWED_SPDX_V2 or (r.get("license") or {}).get("spdx_id") == "NOASSERTION")
            and seen_repo_cnt[r["full_name"].lower()] < args.max_per_repo
            and seen_org_cnt[r["full_name"].split("/")[0].lower()] < args.max_per_org
        ]
        # Prioritize targeted audio/rf/usb repos and known_pcb repos
        prio_tags = {"audio_codec", "rf_sdr", "usb_esd", "dcdc_power"}
        cand_repos.sort(
            key=lambda r: (
                0 if any(t in prio_tags for t in (r.get("domain_tags") or [])) else 1,
                0 if r.get("has_known_pcb") else 1,
                0 if (r.get("license") or {}).get("spdx_id") in ALLOWED_SPDX_V2 else 1,
                -min(int(r.get("stars", 0)), 300),
                rng.random(),
            )
        )
        print(
            f"[{tag_label}] Inspecting {len(cand_repos)} uninspected repos (boards={len(accepted)}/{target_total})...",
            flush=True,
        )
        added_here = 0
        since_ckpt = 0
        for i in range(0, len(cand_repos), 48):
            if len(accepted) >= target_total:
                break
            chunk = [
                r for r in cand_repos[i : i + 48]
                if seen_repo_cnt[r["full_name"].lower()] < args.max_per_repo
                and seen_org_cnt[r["full_name"].split("/")[0].lower()] < args.max_per_org
            ]
            if not chunk:
                continue
            cand_files: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.tree_workers) as ex:
                futs = {
                    ex.submit(discover_pcb_and_sch_in_repo, client, r, args.max_per_repo): r["full_name"].lower()
                    for r in chunk
                }
                for fut in concurrent.futures.as_completed(futs):
                    rname = futs[fut]
                    inspected_repos.add(rname)
                    try:
                        found = fut.result()
                        if found:
                            # Prefer files with a co-located .kicad_sch!
                            found.sort(key=lambda c: (0 if c.get("root_sch_path") else 1, -int(c.get("size", 0))))
                            cand_files.extend(found)
                    except Exception:
                        pass

            if not cand_files:
                continue

            # Prioritize co-located .kicad_sch candidates first
            cand_files.sort(key=lambda c: (0 if c.get("root_sch_path") else 1, -int(c.get("size", 0))))

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
                futs = [
                    ex.submit(evaluate_candidate_board, client, c, raw_v2_dir, locked_shas, locked_fps)
                    for c in cand_files
                ]
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        item = fut.result()
                    except Exception:
                        item = None
                    if item is None:
                        continue
                    rec, content, out_path, sch_payload = item
                    rl = rec["repo"].lower()
                    org = rec["org"].lower()
                    if len(accepted) >= target_total:
                        continue
                    if rl in locked_repos:
                        continue
                    if rec["board_id"] in seen_ids or rec["sha256"] in seen_sha or rec["struct_fingerprint"] in seen_fp:
                        continue
                    if seen_repo_cnt[rl] >= args.max_per_repo or seen_org_cnt[org] >= args.max_per_org:
                        continue

                    # Quality gate: always accept .kicad_sch-matched boards; for non-sch accept rich multi-IC or priority domain boards
                    is_sch = bool(rec.get("sch_matched"))
                    doms = set(rec.get("domain_tags") or [])
                    is_rich = int(rec.get("num_ics", 0)) >= 2 and int(rec.get("num_passives", 0)) >= 18
                    is_prio = bool(doms & {"audio_codec", "rf_sdr"})
                    if not is_sch and not (is_rich or is_prio):
                        continue

                    out_path.write_bytes(content)
                    if sch_payload is not None:
                        save_sch_bundle(rec["board_id"], sch_payload[0], sch_payload[1])
                    seen_ids.add(rec["board_id"])
                    seen_sha.add(rec["sha256"])
                    seen_fp.add(rec["struct_fingerprint"])
                    locked_shas.add(rec["sha256"])
                    locked_fps.add(rec["struct_fingerprint"])
                    seen_repo_cnt[rl] += 1
                    seen_org_cnt[org] += 1
                    accepted.append(rec)
                    added_here += 1
                    since_ckpt += 1
                    if since_ckpt >= 50:
                        _save_all()
                        since_ckpt = 0

            n_sch = sum(1 for b in accepted if b.get("sch_matched"))
            print(
                f"[{tag_label}] boards={len(accepted):4d}/{target_total} (+{len(accepted)-start_count}) "
                f"| sch={n_sch:4d} | inspected={len(inspected_repos):5d} | {time.time()-t0:6.1f}s",
                flush=True,
            )
        _save_all()
        return added_here

    # Wave 1: Inspect any leftover uninspected repos already in crawl_state repo_pool first!
    if len(accepted) < target_total:
        _inspect_and_collect_batch("v21_pool")

    # Wave 2: Targeted Repo Search for Audio / High-Speed Diff / RF / Power (safe non-OR queries!)
    if len(accepted) < target_total:
        for dom_tag, base_q in TARGETED_REPO_QUERIES:
            if len(accepted) >= target_total:
                break
            ckey = f"v21_repo::{dom_tag}::{base_q}"
            if ckey in completed_queries:
                continue
            added_r = search_query_adaptive(
                client, dom_tag, base_q, "2020-01-01", "2026-12-31", repo_pool, locked_repos, max_pages=4
            )
            completed_queries.add(ckey)
            print(f"[v21_repo_search] {dom_tag:12s} '{base_q}' +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        _inspect_and_collect_batch("v21_repo")

    # Wave 3: Targeted Code Search inside .kicad_pcb files (Audio ICs, Diff Interfaces, RF, MCU)
    batch_q = 0
    for dom_tag, kw, lo_b, hi_b in TARGETED_CODE_QUERIES:
        if len(accepted) >= target_total:
            break
        ckey = f"v21_code::{dom_tag}::{kw}"
        if ckey in completed_queries:
            continue
        before_keys = set(repo_pool.keys())
        added_r = search_code_pcb_bucket(
            client, lo_b, hi_b, repo_pool, locked_repos, max_pages=5, keyword=kw, start_page=1
        )
        # Tag newly discovered repos with the targeted domain
        for k in set(repo_pool.keys()) - before_keys:
            tags = repo_pool[k].setdefault("domain_tags", [])
            if dom_tag not in tags:
                tags.append(dom_tag)
            repo_pool[k]["has_known_pcb"] = True
        completed_queries.add(ckey)
        print(f"[v21_code_search] {dom_tag:12s} kw={kw:10s} +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        batch_q += 1
        if batch_q % 6 == 0:
            _inspect_and_collect_batch(f"v21_code_{batch_q}")

    if len(accepted) < target_total:
        _inspect_and_collect_batch("v21_code_final")

    # Wave 4: If still below target, widen code search across KiCad 7/8/9 routed schematics/PCBs
    extra_kws = [
        ("mcu_xtal", "kicad_pcb", 65_000, 110_000, 1),
        ("mcu_xtal", "kicad_pcb", 110_001, 180_000, 1),
        ("mcu_xtal", "kicad_pcb", 180_001, 320_000, 1),
        ("mcu_xtal", "kicad_pcb", 320_001, 650_000, 1),
        ("mcu_xtal", "kicad_pcb", 650_001, 2_000_000, 1),
        ("mcu_xtal", "kicad_pcb", 65_000, 110_000, 6),
        ("mcu_xtal", "kicad_pcb", 110_001, 180_000, 6),
        ("mcu_xtal", "kicad_pcb", 180_001, 320_000, 6),
        ("mcu_xtal", "kicad_pcb", 320_001, 650_000, 6),
    ]
    for dom_tag, kw, lo_b, hi_b, spage in extra_kws:
        if len(accepted) >= target_total:
            break
        ckey = f"v21_w4::{lo_b}_{hi_b}_p{spage}"
        if ckey in completed_queries:
            continue
        added_r = search_code_pcb_bucket(
            client, lo_b, hi_b, repo_pool, locked_repos, max_pages=5, keyword=kw, start_page=spage
        )
        completed_queries.add(ckey)
        print(f"[v21_w4_search] {ckey:24s} +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        _inspect_and_collect_batch("v21_w4")

    # Wave 5: 100% Open-Licensed KiCad 7/8/9 Repo Search (license: filter guarantees zero license waste!)
    w5_queries: List[Tuple[str, str, str, str]] = [
        ("audio_codec", "kicad audio license:mit", "2021-01-01", "2026-12-31"),
        ("audio_codec", "kicad synth license:mit", "2021-01-01", "2026-12-31"),
        ("audio_codec", "kicad dac license:mit", "2021-01-01", "2026-12-31"),
        ("audio_codec", "kicad audio license:cc-by-sa-4.0", "2020-01-01", "2026-12-31"),
        ("audio_codec", "kicad audio license:apache-2.0", "2020-01-01", "2026-12-31"),
        ("usb_esd", "kicad usb license:mit stars:0..15", "2023-01-01", "2026-12-31"),
        ("usb_esd", "kicad ethernet license:mit", "2021-01-01", "2026-12-31"),
        ("usb_esd", "kicad can license:mit stars:0..15", "2022-01-01", "2026-12-31"),
        ("rf_sdr", "kicad lora license:mit stars:0..15", "2022-01-01", "2026-12-31"),
        ("rf_sdr", "kicad rf license:mit stars:0..15", "2022-01-01", "2026-12-31"),
        ("rf_sdr", "kicad ble license:mit stars:0..15", "2022-01-01", "2026-12-31"),
        ("dcdc_power", "kicad power license:mit stars:0..15", "2023-01-01", "2026-12-31"),
        ("dcdc_power", "kicad motor license:mit stars:0..15", "2023-01-01", "2026-12-31"),
        ("sensor_imu", "kicad sensor license:mit stars:0..15", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad stm32 license:mit stars:0..12", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad esp32 license:mit stars:0..12", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad rp2040 license:mit stars:0..12", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad pcb license:mit stars:0..4", "2024-06-01", "2026-12-31"),
        ("mcu_xtal", "kicad pcb license:mit stars:0..4", "2023-01-01", "2024-05-31"),
        ("mcu_xtal", "kicad pcb license:apache-2.0 stars:0..20", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad pcb license:bsd-3-clause stars:0..20", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad pcb license:cc-by-4.0 stars:0..20", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad pcb license:cc-by-sa-4.0 stars:0..20", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "kicad schematic license:mit stars:0..10", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb hardware kicad license:mit stars:0..10", "2023-01-01", "2026-12-31"),
    ]
    for q_idx, (dom_tag, base_q, d_start, d_end) in enumerate(w5_queries, 1):
        if len(accepted) >= target_total:
            break
        ckey = f"v21_w5::{dom_tag}::{base_q}::{d_start}"
        if ckey in completed_queries:
            continue
        added_r = search_query_adaptive(
            client, dom_tag, base_q, d_start, d_end, repo_pool, locked_repos, max_pages=10
        )
        completed_queries.add(ckey)
        print(f"[v21_w5_search] ({q_idx:02d}/{len(w5_queries)}) {dom_tag:10s} '{base_q}' +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        if q_idx % 3 == 0 or added_r >= 150:
            _inspect_and_collect_batch(f"v21_w5_{q_idx}")

    if len(accepted) < target_total:
        _inspect_and_collect_batch("v21_w5_final")

    # Wave 6: Open-Licensed Hardware/PCB repos that do NOT put "kicad" in repo title/description!
    # Every result is 100% open-licensed; git tree inspection filters for real .kicad_pcb + .kicad_sch.
    w6_queries: List[Tuple[str, str, str, str]] = [
        ("audio_codec", "eurorack license:mit", "2019-01-01", "2026-12-31"),
        ("audio_codec", "eurorack license:cc-by-sa-4.0", "2019-01-01", "2026-12-31"),
        ("audio_codec", "audio pcb license:mit", "2020-01-01", "2026-12-31"),
        ("audio_codec", "synth pcb license:mit", "2020-01-01", "2026-12-31"),
        ("audio_codec", "dac pcb license:mit", "2020-01-01", "2026-12-31"),
        ("audio_codec", "amplifier pcb license:mit", "2020-01-01", "2026-12-31"),
        ("usb_esd", "ethernet pcb license:mit", "2020-01-01", "2026-12-31"),
        ("usb_esd", "usb-c pcb license:mit", "2021-01-01", "2026-12-31"),
        ("usb_esd", "can bus pcb license:mit", "2020-01-01", "2026-12-31"),
        ("usb_esd", "rs485 pcb license:mit", "2020-01-01", "2026-12-31"),
        ("rf_sdr", "lora pcb license:mit", "2020-01-01", "2026-12-31"),
        ("rf_sdr", "sdr pcb license:mit", "2020-01-01", "2026-12-31"),
        ("rf_sdr", "gnss pcb license:mit", "2020-01-01", "2026-12-31"),
        ("rf_sdr", "nrf52 pcb license:mit", "2020-01-01", "2026-12-31"),
        ("dcdc_power", "bms pcb license:mit", "2020-01-01", "2026-12-31"),
        ("dcdc_power", "foc pcb license:mit", "2020-01-01", "2026-12-31"),
        ("dcdc_power", "motor driver pcb license:mit", "2020-01-01", "2026-12-31"),
        ("dcdc_power", "power supply pcb license:mit", "2021-01-01", "2026-12-31"),
        ("sensor_imu", "sensor pcb license:mit", "2022-01-01", "2026-12-31"),
        ("sensor_imu", "flight controller pcb license:mit", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "fpga pcb license:mit", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "stm32 pcb license:mit", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "stm32 pcb license:apache-2.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "esp32 pcb license:mit", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "rp2040 pcb license:mit", "2021-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb schematic license:mit stars:1..50", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb schematic license:apache-2.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb schematic license:bsd-3-clause", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb schematic license:cc-by-4.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb schematic license:cc-by-sa-4.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "hardware pcb license:cern-ohl-s-2.0", "2019-01-01", "2026-12-31"),
        ("mcu_xtal", "hardware pcb license:cern-ohl-p-2.0", "2019-01-01", "2026-12-31"),
        ("mcu_xtal", "hardware pcb license:mit stars:2..30", "2023-01-01", "2026-12-31"),
        ("mcu_xtal", "hardware pcb license:mit stars:0..1", "2024-06-01", "2026-12-31"),
    ]
    for q_idx, (dom_tag, base_q, d_start, d_end) in enumerate(w6_queries, 1):
        if len(accepted) >= target_total:
            break
        ckey = f"v21_w6::{dom_tag}::{base_q}::{d_start}"
        if ckey in completed_queries:
            continue
        added_r = search_query_adaptive(
            client, dom_tag, base_q, d_start, d_end, repo_pool, locked_repos, max_pages=10
        )
        completed_queries.add(ckey)
        print(f"[v21_w6_search] ({q_idx:02d}/{len(w6_queries)}) {dom_tag:10s} '{base_q}' +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        if q_idx % 4 == 0 or added_r >= 250:
            _inspect_and_collect_batch(f"v21_w6_{q_idx}")

    if len(accepted) < target_total:
        _inspect_and_collect_batch("v21_w6_final")

    # Wave 7: Broad open-licensed PCB/Hardware/Audio/Electronics sweep across 2020..2026
    w7_queries: List[Tuple[str, str, str, str]] = [
        ("audio_codec", "eurorack license:cc-by-4.0", "2018-01-01", "2026-12-31"),
        ("audio_codec", "eurorack license:apache-2.0", "2018-01-01", "2026-12-31"),
        ("audio_codec", "eurorack license:bsd-3-clause", "2018-01-01", "2026-12-31"),
        ("audio_codec", "synthesizer pcb license:mit", "2019-01-01", "2026-12-31"),
        ("audio_codec", "synthesizer hardware license:mit", "2019-01-01", "2026-12-31"),
        ("audio_codec", "audio hardware license:mit", "2020-01-01", "2026-12-31"),
        ("audio_codec", "guitar pedal pcb license:mit", "2019-01-01", "2026-12-31"),
        ("usb_esd", "usb pcb license:mit", "2022-01-01", "2026-12-31"),
        ("usb_esd", "interface pcb license:mit", "2021-01-01", "2026-12-31"),
        ("rf_sdr", "radio pcb license:mit", "2020-01-01", "2026-12-31"),
        ("rf_sdr", "gps pcb license:mit", "2020-01-01", "2026-12-31"),
        ("dcdc_power", "battery pcb license:mit", "2021-01-01", "2026-12-31"),
        ("dcdc_power", "charger pcb license:mit", "2021-01-01", "2026-12-31"),
        ("dcdc_power", "buck pcb license:mit", "2020-01-01", "2026-12-31"),
        ("sensor_imu", "imu pcb license:mit", "2020-01-01", "2026-12-31"),
        ("sensor_imu", "robot pcb license:mit", "2021-01-01", "2026-12-31"),
        ("sensor_imu", "drone pcb license:mit", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "controller pcb license:mit", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "devboard pcb license:mit", "2021-01-01", "2026-12-31"),
        ("mcu_xtal", "carrier board pcb license:mit", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "electronics pcb license:mit", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:mit stars:2..15", "2024-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:mit stars:2..15", "2022-01-01", "2023-12-31"),
        ("mcu_xtal", "pcb license:mit stars:1..1", "2024-06-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:apache-2.0 stars:1..50", "2022-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:cc-by-sa-4.0 stars:1..50", "2021-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:bsd-3-clause stars:1..50", "2021-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:cern-ohl-s-2.0", "2019-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:cern-ohl-p-2.0", "2019-01-01", "2026-12-31"),
    ]
    for q_idx, (dom_tag, base_q, d_start, d_end) in enumerate(w7_queries, 1):
        if len(accepted) >= target_total:
            break
        ckey = f"v21_w7::{dom_tag}::{base_q}::{d_start}"
        if ckey in completed_queries:
            continue
        added_r = search_query_adaptive(
            client, dom_tag, base_q, d_start, d_end, repo_pool, locked_repos, max_pages=10
        )
        completed_queries.add(ckey)
        print(f"[v21_w7_search] ({q_idx:02d}/{len(w7_queries)}) {dom_tag:10s} '{base_q}' +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        if q_idx % 4 == 0 or added_r >= 250:
            _inspect_and_collect_batch(f"v21_w7_{q_idx}")

    if len(accepted) < target_total:
        _inspect_and_collect_batch("v21_w7_final")

    # Wave 8: Ultra-high-yield CERN-OHL (W/S/P/1.2) + CC-BY + 2024-2026 MIT PCB sweep (~90%+ .kicad_sch rate!)
    w8_queries: List[Tuple[str, str, str, str]] = [
        ("mcu_xtal", "license:cern-ohl-s-2.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "license:cern-ohl-p-2.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "license:cern-ohl-w-2.0", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "license:cern-ohl-1.2", "2018-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:cc-by-4.0 stars:0..50", "2020-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:mit stars:0..0", "2025-01-01", "2026-12-31"),
        ("mcu_xtal", "pcb license:mit stars:0..0", "2024-01-01", "2024-12-31"),
        ("mcu_xtal", "pcb license:apache-2.0 stars:0..0", "2023-01-01", "2026-12-31"),
    ]
    for q_idx, (dom_tag, base_q, d_start, d_end) in enumerate(w8_queries, 1):
        if len(accepted) >= target_total:
            break
        ckey = f"v21_w8::{dom_tag}::{base_q}::{d_start}"
        if ckey in completed_queries:
            continue
        added_r = search_query_adaptive(
            client, dom_tag, base_q, d_start, d_end, repo_pool, locked_repos, max_pages=10
        )
        completed_queries.add(ckey)
        print(f"[v21_w8_search] ({q_idx:02d}/{len(w8_queries)}) {dom_tag:10s} '{base_q}' +{added_r:4d} -> pool={len(repo_pool)}", flush=True)
        _inspect_and_collect_batch(f"v21_w8_{q_idx}")

    _save_all()
    n_sch = sum(1 for b in accepted if b.get("sch_matched"))
    print(
        f"\n=== v2.1 Targeted Crawl Complete ===\n"
        f"Total boards      : {len(accepted)} (+{len(accepted)-start_count} added into v2_train)\n"
        f"Schematic matched : {n_sch}\n"
        f"Split counts      : {splits['split_board_counts']}\n"
        f"Elapsed           : {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
