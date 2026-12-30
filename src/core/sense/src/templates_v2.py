"""P4: Build Expanded 7-Family Local Subgraph Topology Template Library v2 (1,500-2,000 templates).

Strictly mines ONLY from v2_train + v2_val (ZERO test or RL_PCB leakage!) across 7 families:
1. audio_codec
2. mcu_xtal_decoupling
3. dcdc_buck_boost
4. usb_esd_interface
5. opamp_adc_frontend
6. rf_matching_filter     (NEW: RF/LNA/LoRa/BLE/GNSS matching & balun filters)
7. sensor_imu_power_mux   (NEW: IMU/MEMS/LDO/load-switch/BMS/fuel-gauge)

Exports:
- artifacts/v2/templates_v2.jsonl
- artifacts/v2/template_index_v2.npz
- artifacts/v2/template_index_v2.bin (exact PGIX v1 binary for zero-dependency Rust engine)
Total combined templates_v2.jsonl + template_index_v2.bin strictly < 4.5 MB.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import onnxruntime as ort

from .schema import ROLE_CLASSES
from .status_v2 import update_status_v2
from .templates import summarize_orientation_and_distance_stats

LAB_ROOT = Path(__file__).resolve().parent.parent

_AUDIO_RE = re.compile(
    r"(ak55|ak44|ak45|ak46|cs43|cs42|cs53|wm89|wm87|pcm1|pcm5|pcm4|tlv320|es90|adau|max98|tpa3|tpa6|uda1|codec|coder|audio|dac|synth)",
    re.IGNORECASE,
)
_MCU_RE = re.compile(
    r"(stm32|rp2040|rp2350|esp32|nrf52|nrf53|atmega|attiny|samd|sam4|lpc1|lpc4|pic1|pic2|pic3|msp430|ch32|gd32|teensy|mk20|imxrt|kinetis|mcu|fpga|ice40|ecp5)",
    re.IGNORECASE,
)
_DCDC_RE = re.compile(
    r"(tps5|tps6|tps4|mp15|mp23|mp24|mp14|lm25|lm26|lmr1|lmr3|xl40|xl60|sy80|sy81|sy82|mt3608|rt80|rt82|lt34|lt86|ltc3|aoz1|ap62|ap63|mcp16|max17|bq24|bq25|buck|boost|dcdc|pmic)",
    re.IGNORECASE,
)
_USB_ESD_RE = re.compile(
    r"(ch340|cp210|ft232|ft2232|usb33|tusb|fusb|usblc|sn65|max485|tja105|mcp251|mcp255|lan87|w5500|dp83|ksz8|usb|can|eth|rs485|uart|phy)",
    re.IGNORECASE,
)
_OPAMP_ADC_RE = re.compile(
    r"(opa1|opa2|opa4|opa16|lm358|lm324|tl07|tl08|ne553|mcp60|mcp35|ad8|ad7|ads1|ads8|ina1|ina2|ina3|ltc2|max31|max4|mcp32|mcp34|hx711|opamp|amp|adc)",
    re.IGNORECASE,
)
_RF_RE = re.compile(
    r"(sx126|sx127|sx128|rfm9|cc110|cc25|nrf24|esp32-c|esp32-s|nrf528|nrf91|ublox|neo-6|neo-7|neo-8|neo-m|gnss|gps|lora|balun|lna|rf_sw|pe42|sky13|adl5|bga|rf_|radio|sdr|transceiver|antenna)",
    re.IGNORECASE,
)
_SENSOR_PMUX_RE = re.compile(
    r"(mpu6|mpu9|icm2|icm4|bmi1|bmi2|bmi3|lsm6|lsm3|bno0|bme2|bmp2|bmp3|vl53|sht3|sht4|lis3|adxl|ams1117|ap2112|xc6206|me6211|tps21|tps22|tps7|mic5|ld1117|lp59|bq27|lc709|max170|imu|accel|gyro|mag|baro|ldo|mux|load_sw|fuel_gauge|sensor)",
    re.IGNORECASE,
)

FAMILIES_V2: List[str] = [
    "audio_codec",
    "mcu_xtal_decoupling",
    "dcdc_buck_boost",
    "usb_esd_interface",
    "opamp_adc_frontend",
    "rf_matching_filter",
    "sensor_imu_power_mux",
]


def classify_template_family_v2(entry: Dict[str, Any]) -> Tuple[Optional[str], float]:
    ic_txt = f"{entry['ic_value']} {entry['ic_footprint']} {entry['ic_ref']}"
    dom_tags = set(entry.get("domain_tags", []))
    passives = entry["owned_passives"]
    rcnt = Counter(p["role"] for p in passives)
    n_p = len(passives)
    if n_p < 3:
        return None, 0.0

    cat_cnt = Counter(p["category"] for p in passives)
    scores: Dict[str, float] = {}

    # 1. Audio Codec
    s_audio = 0.0
    if _AUDIO_RE.search(ic_txt):
        s_audio += 5.0
    if "audio_codec" in dom_tags:
        s_audio += 1.5
    if rcnt["rc_lc_filter_feed"] >= 1 and (rcnt["hf_decoupling"] + rcnt["bulk_decoupling"]) >= 2:
        s_audio += 2.5
    if rcnt["diff_pair_leg"] >= 2 or rcnt["diff_bridge_cap"] >= 1:
        s_audio += 3.0
    if entry["ic_pin_count"] >= 16 and s_audio >= 4.0:
        scores["audio_codec"] = s_audio + min(3.0, 0.2 * n_p)

    # 2. DC-DC Buck / Boost
    s_dcdc = 0.0
    if rcnt["dcdc_power_loop"] >= 2:
        s_dcdc += 6.0
    elif rcnt["dcdc_power_loop"] == 1:
        s_dcdc += 3.5
    if _DCDC_RE.search(ic_txt):
        s_dcdc += 3.5
    if "dcdc_power" in dom_tags:
        s_dcdc += 1.0
    if rcnt["bulk_decoupling"] >= 1:
        s_dcdc += 1.5
    if s_dcdc >= 4.5:
        scores["dcdc_buck_boost"] = s_dcdc + min(2.5, 0.2 * n_p)

    # 3. MCU Crystal + Decoupling
    s_mcu = 0.0
    if rcnt["xtal_load_cap"] >= 2:
        s_mcu += 5.0
    elif rcnt["xtal_load_cap"] == 1:
        s_mcu += 2.5
    if _MCU_RE.search(ic_txt):
        s_mcu += 4.0
    if entry["ic_pin_count"] >= 24 and rcnt["hf_decoupling"] >= 3:
        s_mcu += 3.0
    if rcnt["pull_bias_series"] >= 2:
        s_mcu += 1.0
    if s_mcu >= 5.0:
        scores["mcu_xtal_decoupling"] = s_mcu + min(3.0, 0.15 * n_p)

    # 4. USB / ESD / Interface
    s_usb = 0.0
    if rcnt["esd_protection"] >= 1:
        s_usb += 4.5
    if _USB_ESD_RE.search(ic_txt):
        s_usb += 4.0
    if "usb_esd" in dom_tags:
        s_usb += 1.5
    if rcnt["diff_pair_leg"] >= 2:
        s_usb += 2.0
    if s_usb >= 4.0:
        scores["usb_esd_interface"] = s_usb + min(2.0, 0.2 * n_p)

    # 5. Op-Amp / ADC Analog Frontend
    s_op = 0.0
    if _OPAMP_ADC_RE.search(ic_txt):
        s_op += 5.0
    if "analog_adc" in dom_tags and entry["ic_pin_count"] <= 32:
        s_op += 1.5
    if rcnt["rc_lc_filter_feed"] >= 1 or rcnt["diff_bridge_cap"] >= 1:
        s_op += 2.5
    if rcnt["pull_bias_series"] >= 2 and rcnt["hf_decoupling"] >= 1:
        s_op += 2.0
    if s_op >= 4.0:
        scores["opamp_adc_frontend"] = s_op + min(2.5, 0.2 * n_p)

    # 6. RF Matching & Filter (NEW)
    s_rf = 0.0
    if _RF_RE.search(ic_txt):
        s_rf += 5.5
    if "rf_sdr" in dom_tags:
        s_rf += 2.0
    if cat_cnt["L"] >= 1 and cat_cnt["C"] >= 2 and rcnt["dcdc_power_loop"] == 0:
        s_rf += 2.5
    if rcnt["xtal_load_cap"] >= 1 and ("rf_sdr" in dom_tags or _RF_RE.search(ic_txt)):
        s_rf += 1.5
    if s_rf >= 4.5:
        scores["rf_matching_filter"] = s_rf + min(2.5, 0.2 * n_p)

    # 7. Sensor / IMU / Power Mux / LDO (NEW)
    s_sm = 0.0
    if _SENSOR_PMUX_RE.search(ic_txt):
        s_sm += 5.5
    if "sensor_imu" in dom_tags:
        s_sm += 2.0
    if entry["ic_pin_count"] <= 24 and (rcnt["hf_decoupling"] + rcnt["bulk_decoupling"]) >= 2 and rcnt["dcdc_power_loop"] == 0:
        s_sm += 1.5
    if rcnt["pull_bias_series"] >= 1 and ("sensor_imu" in dom_tags or _SENSOR_PMUX_RE.search(ic_txt)):
        s_sm += 1.5
    if s_sm >= 4.5:
        scores["sensor_imu_power_mux"] = s_sm + min(2.5, 0.2 * n_p)

    if not scores:
        return None, 0.0
    best_fam = max(scores, key=lambda k: scores[k])
    return best_fam, scores[best_fam]


def _normalize_ic_key(val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (val or "").lower())[:12]


def write_pgix_binary(
    out_bin: Path,
    embeddings: np.ndarray,
    role_hists: np.ndarray,
) -> None:
    """Write PGIX v1 little-endian binary: b'PGIX', ver=1, count, emb_dim=64, role_dim=10."""
    count = int(embeddings.shape[0])
    emb_dim = int(embeddings.shape[1]) if count > 0 else 64
    role_dim = int(role_hists.shape[1]) if count > 0 else 10
    header = struct.pack("<4sIIII", b"PGIX", 1, count, emb_dim, role_dim)
    payload = (
        embeddings.astype("<f4", copy=False).tobytes()
        + role_hists.astype("<f4", copy=False).tobytes()
    )
    out_bin.write_bytes(header + payload)


def build_template_library_v2(
    template_meta: List[Dict[str, Any]],
    subgraph_tensor_map: Dict[Tuple[str, str], Dict[str, Any]],
    splits_v2: Dict[str, Any],
    onnx_path: Path,
    out_jsonl: Path,
    out_index_npz: Path,
    out_index_bin: Path,
    target_total: int = 1750,
    max_per_repo_per_family: int = 6,
) -> Dict[str, Any]:
    """Mine 1,500-2,000 deduplicated 7-family templates strictly from train+val."""
    board_splits: Dict[str, str] = {}
    for sp, bids in splits_v2.get("board_splits", {}).items():
        for bid in bids:
            board_splits[bid] = sp

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    by_family: Dict[str, List[Tuple[float, Dict[str, Any]]]] = defaultdict(list)
    for entry in template_meta:
        bid = entry["board_id"]
        # Strictly exclude test split and RL_PCB!
        if entry.get("split") == "test" or board_splits.get(bid) == "test":
            continue
        if "rl_pcb" in entry.get("repo", "").lower():
            continue
        key = (bid, entry["anchor_ic_ref"])
        sg = subgraph_tensor_map.get(key)
        if sg is None or sg["pair_feats"].shape[0] == 0:
            continue
        fam, score = classify_template_family_v2(entry)
        if fam is not None:
            by_family[fam].append((score, entry))

    per_family_cap = 450
    all_by_fam: Dict[str, List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]]] = {}
    family_stats: Dict[str, Any] = {}

    for fam in FAMILIES_V2:
        cands = sorted(by_family.get(fam, []), key=lambda x: -x[0])
        repo_cnt: Counter = Counter()
        fam_seen_vecs: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        fam_items: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]] = []

        for score, entry in cands:
            if len(fam_items) >= per_family_cap:
                break
            if repo_cnt[entry["repo"]] >= max_per_repo_per_family:
                continue

            sg = subgraph_tensor_map[(entry["board_id"], entry["anchor_ic_ref"])]
            pf_pure = sg["pair_feats"].copy()
            pf_pure[:, 16:20] = 0.0
            _, _, g_emb, _ = sess.run(
                None,
                {
                    "node_feats": sg["node_feats"],
                    "adj": sg["adj"],
                    "pair_indices": sg["pair_indices"],
                    "pair_feats": pf_pure,
                },
            )
            g_emb = np.asarray(g_emb, dtype=np.float32)
            g_emb = g_emb / (float(np.linalg.norm(g_emb)) + 1e-8)

            rcnt = Counter(p["role"] for p in entry["owned_passives"])
            r_vec = np.array([rcnt.get(r, 0) for r in ROLE_CLASSES], dtype=np.float32)
            r_norm = float(np.linalg.norm(r_vec))
            if r_norm <= 0:
                continue
            r_vec = r_vec / r_norm

            bid = str(entry["board_id"])
            ic_key = _normalize_ic_key(entry["ic_value"])
            is_dup = False
            for s_bid, s_ic, s_r, s_e in fam_seen_vecs:
                r_cos = float(np.dot(r_vec, s_r))
                e_cos = float(np.dot(g_emb, s_e))
                # Always deduplicate identical multi-channel IC instances on the exact same board
                if bid == s_bid and s_ic and ic_key and s_ic == ic_key and r_cos > 0.985:
                    is_dup = True
                    break
                if s_ic and ic_key and s_ic == ic_key:
                    if r_cos > 0.992 and e_cos > 0.965:
                        is_dup = True
                        break
                elif r_cos > 0.996 and e_cos > 0.990:
                    is_dup = True
                    break
            if is_dup:
                continue

            fam_seen_vecs.append((bid, ic_key, r_vec, g_emb))
            repo_cnt[entry["repo"]] += 1

            p_stats = summarize_orientation_and_distance_stats(entry["owned_passives"])
            compact_parts = []
            for p in sorted(entry["owned_passives"], key=lambda x: x["pin_dist_mm"])[:12]:
                compact_parts.append(
                    {
                        "cat": p["category"],
                        "role": p["role"],
                        "val": (p["value"] or "")[:16],
                        "pkg_mm": [p["length_mm"], p["width_mm"]],
                        "dist_mm": p["pin_dist_mm"],
                        "orient": p["rel_orientation"],
                        "rank": p["series_order_rank"],
                        "sym": p["pair_symmetric"],
                    }
                )

            tpl = {
                "template_id": "",
                "family": fam,
                "board_id": entry["board_id"],
                "quality_score": round(score, 2),
                "source_repo": entry["repo"],
                "license": entry["license"],
                "ic": {
                    "value": (entry["ic_value"] or "")[:32],
                    "pin_count": entry["ic_pin_count"],
                    "pkg_mm": [entry["ic_length_mm"], entry["ic_width_mm"]],
                },
                "role_counts": {r: int(rcnt[r]) for r in ROLE_CLASSES if rcnt[r] > 0},
                "placement_stats": p_stats,
                "canonical_passives": compact_parts,
                "_owned_raw": entry["owned_passives"],
            }
            fam_items.append((tpl, g_emb, r_vec))
        all_by_fam[fam] = fam_items

    # Balance across the 7 families to hit target_total (1500..2000) without starving small families
    quotas = {fam: len(all_by_fam[fam]) for fam in FAMILIES_V2}
    while sum(quotas.values()) > target_total:
        max_fam = max(FAMILIES_V2, key=lambda f: quotas[f])
        if quotas[max_fam] <= 120:
            break
        quotas[max_fam] -= 1

    templates: List[Dict[str, Any]] = []
    embeddings: List[np.ndarray] = []
    role_hists: List[np.ndarray] = []
    tid = 0
    for fam in FAMILIES_V2:
        chosen = all_by_fam[fam][: quotas[fam]]
        fam_orient_agg: Dict[str, Counter] = defaultdict(Counter)
        fam_dist_agg: Dict[str, List[float]] = defaultdict(list)
        repos_used: Set[str] = set()
        for tpl, g_emb, r_vec in chosen:
            owned_raw = tpl.pop("_owned_raw")
            for p in owned_raw:
                fam_orient_agg[p["role"]][p["rel_orientation"]] += 1
                fam_dist_agg[p["role"]].append(float(p["pin_dist_mm"]))
            repos_used.add(tpl["source_repo"])
            tpl["template_id"] = f"{fam}_{tid:04d}"
            templates.append(tpl)
            embeddings.append(g_emb)
            role_hists.append(r_vec)
            tid += 1

        fam_summary = {}
        for r, dists in sorted(fam_dist_agg.items()):
            ds = sorted(dists)
            oc = fam_orient_agg[r]
            ot = max(1, sum(oc.values()))
            fam_summary[r] = {
                "samples": len(ds),
                "median_dist_mm": round(ds[len(ds) // 2], 2),
                "radial_inward_pct": round(100.0 * oc.get("radial_inward", 0) / ot, 1),
                "radial_outward_pct": round(100.0 * oc.get("radial_outward", 0) / ot, 1),
                "tangential_pct": round(100.0 * oc.get("tangential", 0) / ot, 1),
            }
        family_stats[fam] = {
            "num_templates": len(chosen),
            "unique_repos": len(repos_used),
            "candidate_pool": len(by_family.get(fam, [])),
            "role_priors": fam_summary,
        }

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for tpl in templates:
            f.write(json.dumps(tpl, ensure_ascii=False, separators=(",", ":")) + "\n")

    emb_mat = np.stack(embeddings, axis=0).astype(np.float32) if embeddings else np.zeros((0, 64), dtype=np.float32)
    hist_mat = np.stack(role_hists, axis=0).astype(np.float32) if role_hists else np.zeros((0, len(ROLE_CLASSES)), dtype=np.float32)
    tpl_ids = np.array([t["template_id"] for t in templates])
    tpl_fams = np.array([t["family"] for t in templates])

    np.savez_compressed(
        out_index_npz,
        embeddings=emb_mat,
        role_hists=hist_mat,
        template_ids=tpl_ids,
        families=tpl_fams,
    )
    write_pgix_binary(out_index_bin, emb_mat, hist_mat)

    jsonl_bytes = out_jsonl.stat().st_size
    bin_bytes = out_index_bin.stat().st_size
    npz_bytes = out_index_npz.stat().st_size
    comb_mb = (jsonl_bytes + bin_bytes) / (1024.0 * 1024.0)

    return {
        "total_templates": len(templates),
        "jsonl_bytes": jsonl_bytes,
        "bin_bytes": bin_bytes,
        "npz_bytes": npz_bytes,
        "jsonl_plus_bin_mb": round(comb_mb, 3),
        "under_4_5mb": comb_mb <= 4.5,
        "family_stats": family_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P4: Build 7-family v2 template library + PGIX binary.")
    parser.add_argument("--target-total", type=int, default=1750)
    args = parser.parse_args()

    proc_dir = LAB_ROOT / "data" / "processed_v2"
    art_dir = LAB_ROOT / "artifacts" / "v2"
    splits_v2 = json.loads((LAB_ROOT / "data" / "splits_v2.json").read_text(encoding="utf-8"))

    with (proc_dir / "template_meta_v2.pkl").open("rb") as f:
        template_meta = pickle.load(f)

    sg_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sp in ("train", "val"):
        with (proc_dir / f"{sp}_subgraphs_v2.pkl").open("rb") as f:
            for sg in pickle.load(f):
                sg_map[(sg["board_id"], sg["anchor_ic_ref"])] = sg

    summary = build_template_library_v2(
        template_meta=template_meta,
        subgraph_tensor_map=sg_map,
        splits_v2=splits_v2,
        onnx_path=art_dir / "subcircuit_gps_v2.onnx",
        out_jsonl=art_dir / "templates_v2.jsonl",
        out_index_npz=art_dir / "template_index_v2.npz",
        out_index_bin=art_dir / "template_index_v2.bin",
        target_total=args.target_total,
    )
    (art_dir / "template_summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    update_status_v2(
        stage="P4_templates",
        current_exp="templates_v2_ready",
        metrics_snapshot={
            "total_templates": summary["total_templates"],
            "jsonl_plus_bin_mb": summary["jsonl_plus_bin_mb"],
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
