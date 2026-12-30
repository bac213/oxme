"""Prepare Wave 3 Targeted Thin-L2 Paired Sch+PCB Shards (7 underrepresented L2 families).

Strictly excludes test_boards, bench_50, and Wave 1/2 already-scored (board_id, ref) pairs.
Reuses `_render_paired_board_group` & `_copy_items_to_dir` from `prepare_paired_shards.py`
and emits Wave-2-schema-compatible prompts for `validate_rag_output.py --wave 2`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

RAG_LAB = Path(r"e:\rwkk\tools\pcb-rag-judge-lab")
GNN_LAB = Path(r"e:\rwkk\tools\pcb-gnn-lab")
SCH_LAB = Path(r"e:\rwkk\tools\pcb-sch-lab")

sys.path.insert(0, str(RAG_LAB / "src"))
sys.path.insert(0, str(GNN_LAB))

from generate_wave2_prompts import L2_LIST_STR, WAVE2_PROMPT_TEMPLATE  # noqa: E402
from prepare_paired_shards import _copy_items_to_dir, _render_paired_board_group  # noqa: E402
from src.kicad_parser import parse_kicad_pcb  # noqa: E402

# 7 underrepresented L2 families (with tightened regexes excluding XC6206 LDO & HMC5883L magnetometer)
THIN_L2_SPECS: Dict[str, Tuple[str, re.Pattern[str], re.Pattern[str] | None]] = {
    "fpga_or_soc_power_io": (
        "mcu_xtal_decoupling",
        re.compile(
            r"\b(ice40|ecp5|zynq|artix|spartan|gowin|gw1n|gw2a|xc7[aksz]|xc6[sv]|ep4ce|ep2c|10m0[248]|max10|lcmxo|machxo|allwinner|rk35|imx[68]|am335|fpga)\w*",
            re.I,
        ),
        re.compile(r"xc62\d|xc63\d", re.I),
    ),
    "lvds_or_highspeed_diff": (
        "usb_esd_interface",
        re.compile(
            r"\b(sn65lvds|ds90[lc]|tfp410|adv751|tpd12s|sil9|sii9|lt891|tc358|ch703|pi3hd|sn75dp|tmds|mipi_dsi|mipi_csi|hdmi|lvds|pcie)\w*",
            re.I,
        ),
        None,
    ),
    "led_or_relay_driver": (
        "sensor_imu_power_mux",
        re.compile(
            r"\b(uln2003|uln2803|tlc59|is31fl|ht16k|max7219|tpic6|tps6116|lm340|al880|pt4115|pc817|el817|tlp521|g5v-|srd-05|hk4100|ws2812|sk6812|apa102)\w*",
            re.I,
        ),
        None,
    ),
    "i2c_spi_level_shift_io": (
        "usb_esd_interface",
        re.compile(
            r"\b(txs010|txb010|lsf010|sn74lvc[1248]|sn74axc|sn74avc|pca95[0-9]|tca95[0-9]|pcf857|mcp230|mcp23s|74hc595|74hc165|iso154|adum12)\w*",
            re.I,
        ),
        None,
    ),
    "gnss_or_antenna_frontend": (
        "rf_matching_filter",
        re.compile(
            r"\b(neo-m|neo-6|neo-7|neo-8|neo-f|max-m8|max-m10|sam-m8|zed-f9|l76|l86|lc76|atgm33|pa1010|mt3339|max2659|bga7|ublox|gnss)\w*",
            re.I,
        ),
        None,
    ),
    "analog_mux_or_reference": (
        "opamp_adc_frontend",
        re.compile(
            r"\b(3253|cd4051|cd4052|cd4053|74hc4051|74hc4052|ts5a|tmux1|adg[0-9]{3}|dg4[0-9]{2}|ref3[0-9]{3}|ref5[0-9]{3}|lm4040|tl431|adr4|mcp472|dac8|dac7|max5[0-9]{3})\w*",
            re.I,
        ),
        None,
    ),
    "rf_switch_or_lna_pa": (
        "rf_matching_filter",
        re.compile(
            r"\b(pe42[0-9]{2}|sky13[0-9]|sky65|sky66|rfx24|se243|hmc[1-46-9][0-9]{2}|spf51|bga28|qpl9|sa612|ne602|si47[0-9]{2}|rda58|ad83[0-9]{2}|rf_switch|lna)\w*",
            re.I,
        ),
        re.compile(r"hmc5883|hmc5983", re.I),
    ),
}


def _collect_existing_used_keys() -> Tuple[Set[str], Set[Tuple[str, str]]]:
    used_ids: Set[str] = set()
    used_board_ic: Set[Tuple[str, str]] = set()
    shards_root = RAG_LAB / "shards"
    for mp in shards_root.glob("*/manifest.json"):
        if mp.parent.name.startswith("wave3_thin_"):
            continue
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            for it in data.get("items", []):
                iid = it.get("id", "")
                if iid:
                    used_ids.add(iid)
                fp = mp.parent / "facts" / f"{iid}.yaml"
                if fp.exists():
                    # Quick regex extract board_id and anchor_ic ref
                    txt = fp.read_text(encoding="utf-8", errors="ignore")[:900]
                    mb = re.search(r"^board_id:\s*['\"]?([^\s'\"]+)", txt, re.M)
                    mr = re.search(r"^\s+ref:\s*['\"]?([^\s'\"]+)", txt, re.M)
                    if mb and mr:
                        used_board_ic.add((mb.group(1), mr.group(1).upper()))
        except Exception:
            continue
    return used_ids, used_board_ic


def _scan_board_for_thin_ics(args: Tuple[str, str, str, int, List[str], bool, Set[Tuple[str, str]]]) -> List[Dict[str, Any]]:
    bid, repo, pcb_path_str, stars, sch_files, has_curated, used_board_ic = args
    pcb_path = Path(pcb_path_str)
    out: List[Dict[str, Any]] = []
    try:
        parsed = parse_kicad_pcb(pcb_path)
        if not parsed.components or len(parsed.components) < 6:
            return out
        # Pre-read schematic texts once to verify presence
        sch_blob = ""
        for sf in sch_files:
            try:
                sch_blob += "\n" + Path(sf).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
        if not sch_blob:
            return out

        picked_cats: Set[str] = set()
        for c in parsed.components:
            if len(c.pads) < 3:
                continue
            ref_u = (c.ref or "").strip().upper()
            if not ref_u or ref_u.startswith(("#", "TP", "MH", "H", "FID")):
                continue
            if (bid, ref_u) in used_board_ic:
                continue
            val = (c.value or "").strip()
            fp = (c.footprint or "").strip()
            search_str = f"{val} {fp}"
            if len(val) < 3:
                continue

            matched_cat = None
            for cat, (fam, pat, neg) in THIN_L2_SPECS.items():
                if cat in picked_cats:
                    continue
                if pat.search(search_str) and not (neg and neg.search(search_str)):
                    matched_cat = (cat, fam)
                    break
            if not matched_cat:
                continue

            # Must appear in schematic by ref or value
            if f'"{c.ref}"' not in sch_blob and f'"{val}"' not in sch_blob:
                continue

            # Require at least 2 connected nearby components so crop is informative
            ic_nets = {p.net_name for p in c.pads if p.net_name}
            if len(ic_nets) < 2:
                continue
            conn_cnt = 0
            for other in parsed.components:
                if other.ref == c.ref:
                    continue
                d = ((other.x - c.x) ** 2 + (other.y - c.y) ** 2) ** 0.5
                if d <= 24.0 and any(p.net_name in ic_nets for p in other.pads if p.net_name):
                    conn_cnt += 1
                    if conn_cnt >= 3:
                        break
            if conn_cnt < 2:
                continue

            cat, fam = matched_cat
            picked_cats.add(cat)
            xs = [p.abs_x for p in c.pads]
            ys = [p.abs_y for p in c.pads]
            pkg_w = round(max(xs) - min(xs), 2) if xs else 4.0
            pkg_h = round(max(ys) - min(ys), 2) if ys else 4.0
            safe_ref = re.sub(r"[^A-Za-z0-9_]+", "_", ref_u)
            tid = f"w3t_{bid[:36]}__{safe_ref}"
            q_score = min(95.0, 55.0 + min(25.0, conn_cnt * 6.0) + min(15.0, stars * 0.2) + (10.0 if has_curated else 0.0))
            out.append({
                "template_id": tid,
                "board_id": bid,
                "source_repo": repo,
                "license": "open_source_verified",
                "family": fam,
                "quality_score": round(q_score, 2),
                "target_l2_hint": cat,
                "ic": {
                    "ref": c.ref,
                    "value": val[:48],
                    "pin_count": len(c.pads),
                    "pkg_mm": [pkg_w, pkg_h],
                },
                "_pcb_path": pcb_path_str,
                "_sch_files": sch_files,
                "_has_curated_sch": has_curated,
                "_stars": stars,
            })
    except Exception:
        pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cat", type=int, default=28, help="Target rendered pairs per thin L2 category")
    ap.add_argument("--num-shards", type=int, default=4, help="Number of balanced output shards")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    used_ids, used_board_ic = _collect_existing_used_keys()
    print(f"[wave3-thin] excluding {len(used_ids)} existing IDs & {len(used_board_ic)} (board,ref) pairs", flush=True)

    splits = json.loads((GNN_LAB / "data" / "splits_v2.json").read_text(encoding="utf-8"))
    bs = splits.get("board_splits", {})
    test_boards = set(bs["test"]) if "test" in bs and isinstance(bs["test"], list) else {k for k, v in bs.items() if v == "test"}

    manifest = json.loads((GNN_LAB / "data" / "manifest_v2.json").read_text(encoding="utf-8"))["boards"]
    bmap = {b["board_id"]: b for b in manifest}

    curated = json.loads((SCH_LAB / "data" / "curated_sheets.json").read_text(encoding="utf-8"))
    bench_50 = {str(Path(p).resolve()).lower() for p in curated.get("test_bench_50", [])}
    curated_map = {str(Path(s["path"]).resolve()).lower(): s for s in curated.get("kept_sheets", [])}
    curated_by_board = {
        s.get("board_id", "")
        for s in curated.get("kept_sheets", [])
        if s.get("split") in ("train", "val") and str(Path(s["path"]).resolve()).lower() not in bench_50
    }

    sch_root = GNN_LAB / "data" / "raw_v2_sch"
    # Pre-filter candidate boards by fast schematic Value scan before PCB parsing
    sym_re = re.compile(r'\(property\s+"Value"\s+"([^"]+)"', re.I)
    scan_jobs = []
    for bid, binfo in bmap.items():
        if bid in test_boards:
            continue
        pcb_p = GNN_LAB / binfo["local_file"]
        sdir = sch_root / bid
        if not pcb_p.exists() or not sdir.exists():
            continue
        sfiles = [p for p in sdir.glob("*.kicad_sch") if str(p.resolve()).lower() not in bench_50]
        if not sfiles:
            continue
        quick_hit = False
        for sf in sfiles:
            try:
                vals = " ".join(sym_re.findall(sf.read_text(encoding="utf-8", errors="ignore")))
            except Exception:
                continue
            for _, (_, pat, neg) in THIN_L2_SPECS.items():
                if pat.search(vals) and not (neg and neg.search(vals)):
                    quick_hit = True
                    break
            if quick_hit:
                break
        if quick_hit:
            scan_jobs.append((
                bid,
                binfo.get("repo", bid),
                str(pcb_p),
                int(binfo.get("stars", 0)),
                [str(p) for p in sfiles],
                bid in curated_by_board,
                used_board_ic,
            ))

    print(f"[wave3-thin] pre-filtered {len(scan_jobs)} candidate boards ({time.time()-t0:.1f}s), extracting ICs...", flush=True)
    raw_cands: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_board_for_thin_ics, scan_jobs):
            raw_cands.extend(res)

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in raw_cands:
        if c["template_id"] not in used_ids:
            by_cat[c["target_l2_hint"]].append(c)

    # Select balanced pool (~1.4x quota per cat to absorb any render failures), enforcing repo diversity
    rng = random.Random(20261218)
    selected: List[Dict[str, Any]] = []
    seen_tids: Set[str] = set()
    repo_counts: Dict[str, int] = defaultdict(int)
    pre_quota = int(args.per_cat * 1.45)

    for cat in THIN_L2_SPECS:
        pool = by_cat[cat]
        pool.sort(key=lambda x: ((20.0 if x["_has_curated_sch"] else 0.0) + x["quality_score"]), reverse=True)
        picked = 0
        for max_repo in (1, 2, 3, 5):
            for c in pool:
                if picked >= pre_quota:
                    break
                if c["template_id"] in seen_tids or repo_counts[c["source_repo"]] >= max_repo:
                    continue
                seen_tids.add(c["template_id"])
                repo_counts[c["source_repo"]] += 1
                selected.append(c)
                picked += 1
        print(f"  [pool] {cat:28s}: found={len(pool):3d}, queued_for_render={picked:2d}", flush=True)

    # Render paired Sch + PCB crops
    by_board: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in selected:
        by_board[t["_pcb_path"]].append(t)

    renders_root = RAG_LAB / "renders"
    shards_root = RAG_LAB / "shards"
    rjobs = [(p, ts, renders_root, curated_map) for p, ts in by_board.items()]
    rendered: List[Dict[str, Any]] = []
    cat_by_tid = {t["template_id"]: t["target_l2_hint"] for t in selected}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_render_paired_board_group, rjobs), 1):
            for it in res:
                it["target_l2_hint"] = cat_by_tid.get(it["id"], "unknown")
                it["fact"]["target_l2_hint"] = it["target_l2_hint"]
                rendered.append(it)
            if i % 30 == 0 or i == len(rjobs):
                print(f"  [render] boards {i}/{len(rjobs)} -> rendered {len(rendered)} pairs ({time.time()-t0:.1f}s)", flush=True)

    # Cap each category to per_cat keeping highest quality, then interleave into balanced shards
    final_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in rendered:
        final_by_cat[it["target_l2_hint"]].append(it)

    kept: List[Dict[str, Any]] = []
    cat_summary: Dict[str, int] = {}
    for cat in THIN_L2_SPECS:
        arr = final_by_cat[cat]
        arr.sort(key=lambda x: ((20.0 if x["is_curated_sch"] else 0.0) + x["auto_quality_score"]), reverse=True)
        arr = arr[: args.per_cat]
        cat_summary[cat] = len(arr)
        kept.extend(arr)

    rng.shuffle(kept)
    num_shards = max(2, min(args.num_shards, max(2, len(kept) // 30)))
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(num_shards)]
    for idx, it in enumerate(kept):
        buckets[idx % num_shards].append(it)

    out_dir = RAG_LAB / "outputs"
    pdir = shards_root / "prompts"
    pdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    anti_revert_note = (
        "\n\n## 6. 协同开发防误删铁律\n"
        "- 同仓当前有并发会话正在修改 `packages/` 等代码文件。你严禁执行 `git checkout` / `git restore` / `Remove-Item` 触碰其他目录，只允许写你的校准文件与主输出 JSONL！\n"
    )

    shard_summaries = []
    prompt_entries = []
    for sidx, ch in enumerate(buckets, 1):
        sname = f"wave3_thin_{sidx:02d}"
        sinfo = _copy_items_to_dir(ch, shards_root / sname, sname)
        shard_summaries.append(sinfo)

        pfile = pdir / f"{sname}.md"
        txt = (
            WAVE2_PROMPT_TEMPLATE.format(
                shard=sname,
                count=sinfo["count"],
                shard_dir=sinfo["dir"],
                out_file=str(out_dir / f"{sname}.jsonl"),
                cal_file=str(out_dir / f"{sname}_calibration.json"),
                l2_list=L2_LIST_STR,
            )
            + anti_revert_note
        )
        pfile.write_text(txt, encoding="utf-8")
        prompt_entries.append({
            "shard": sname,
            "count": sinfo["count"],
            "prompt_file": str(pfile),
            "out_file": str(out_dir / f"{sname}.jsonl"),
            "cal_file": str(out_dir / f"{sname}_calibration.json"),
        })

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "wave3_thin_total_pairs": len(kept),
        "target_l2_counts": cat_summary,
        "wave3_thin_shards": shard_summaries,
        "prompts": prompt_entries,
    }
    (shards_root / "wave3_thin_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
