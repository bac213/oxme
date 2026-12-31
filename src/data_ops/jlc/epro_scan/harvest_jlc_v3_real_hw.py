# -*- coding: utf-8 -*-
r"""Sparse-clone, parse, and 4-Gate quality-audit the curated ~37 real-hardware GitHub JLC v3 repos.

Strictly filters out AI-EDA/hackathon fixture repos, sparse-clones ONLY the `.epro`/`.epro2`/`.eprj3`/
`.epcb`/`.esch` files into `datasets/raw_cad/jlc_raw/v3_deep_scan/repos/`, runs `jlc_native_parser`
+ 4-Gate geometric quality check + structural-fingerprint deduplication against existing v2/OSHWHub
`jlc_v1_quality_manifest.json`, and saves accepted normalized exports under `v3_deep_scan/exports/`.
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "src" / "data_ops" / "ad26"),
    str(REPO_ROOT / "src" / "data_ops" / "jlc" / "epro_scan"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths  # noqa: E402
from geom_quality_gate import evaluate_pcb_geometry  # noqa: E402
import jlc_native_parser as JNP  # noqa: E402

JLC_RAW = paths.DATASETS_DIR / "raw_cad" / "jlc_raw"
V2_MANIFEST = JLC_RAW / "epro_scan" / "jlc_v1_quality_manifest.json"
V3_DIR = JLC_RAW / "v3_deep_scan"
CANDS_PATH = V3_DIR / "jlc_v3_new_candidates.jsonl"
REPOS_DIR = V3_DIR / "repos"
EXPORTS_DIR = V3_DIR / "exports"
REPOS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Hand-curated list of genuine human-designed pure-permissive hardware repos from GitHub v3 scan
# (all AI-EDA/review/MCP/CI/hackathon fixture repos excluded!)
CURATED_REAL_HW_REPOS: Set[str] = {
    "EternalIllusion/FlipperCN",
    "enkhbold470/neuromouse26",
    "eggfly/keebdeck_ble",
    "shockley6668/legged-robot-RL",
    "Anduin9527/silver-wolf-999",
    "RyuhungLiu/USB-PD-48V-ORing",
    "chcbaram/baram-dac",
    "chcbaram/baram-hpm-jtag",
    "chcbaram/baram-can",
    "chcbaram/baram-ecat-h6e",
    "lovely-him/esp32-s31-game-machine",
    "AntonVanke/HUB-75E",
    "dsgmxc/2026_fpga_qrs",
    "amithgopakumar/saffron-grow-controller",
    "anonsaber/pcie-to-m2",
    "peculiarimages/BGixie-hardware",
    "yuy426628-crypto/fu-nfc-keychain",
    "AAAzhengdianmoney/nano-pi5-m2-wireless-card",
    "CommandCenter12/esp32-Hacakthon-Dec-10",
    "ImLZzH/flyback-aux-supply",
    "Irislea-miltheus/AsterRelay",
    "LJ3456/dayufish-pcb-keychain",
    "Melody-ly/DRV8701E-Dual-EDA",
    "PrashantHalai-212/STM32-FLIGHT-CONTROLLER",
    "chilly23/Codex-Micropad",
    "gridinwork/LoRa-433-1W-Telemetry-Ground-Station-mLRS",
    "gridinwork/STM32-3-Axis-Gimbal-Controller-DRV8311-SimpleFOC",
    "gridinwork/STM32H743-Flight-Controller-ArduPilot",
    "herewegao/3s-lipo-monitor",
    "horie-t/krilly",
    "licnsug/STM32-Si4713-FM-Transmitter",
    "lizhixiaowangzi-ops/iso-can-f072",
    "lrs2187/EspCalc",
    "unioncyclist/controller-public",
    "wangjiarui007/Ucb102",
    "xiaofu-dop/STC89C52RC-core-board",
    "yoyouC/pedalboard-y4-hardware",
}


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    proxy = env.get("OXME_LOCAL_PROXY", "").strip()
    if proxy and not env.get("HTTPS_PROXY") and not env.get("HTTP_PROXY"):
        env["HTTPS_PROXY"] = proxy
        env["HTTP_PROXY"] = proxy
    return env


GIT_ENV = _git_env()


def run_git(args: List[str], cwd: Path | None = None, timeout: int = 120, tries: int = 2) -> Tuple[bool, str]:
    last_err = ""
    for attempt in range(tries):
        try:
            p = subprocess.run(
                ["git", "-c", "core.longpaths=true", "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30"] + args,
                cwd=str(cwd) if cwd else None,
                env=GIT_ENV,
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            )
            if p.returncode == 0:
                return True, p.stdout
            last_err = (p.stderr or p.stdout or "").strip()[:240]
        except subprocess.TimeoutExpired:
            last_err = f"timeout({timeout}s)"
        except Exception as exc:
            last_err = str(exc)[:240]
        time.sleep(2 * (attempt + 1))
    return False, last_err


def _expected_paths(c: Dict[str, Any]) -> List[str]:
    if c["format"] in ("epro", "epro2"):
        return [c["file"]]
    out = []
    for k in ("pcb_files", "sch_files"):
        out.extend(c.get(k) or [])
    return out


def _sparse_patterns(items: List[Dict[str, Any]]) -> List[str]:
    pats: List[str] = []
    seen = set()
    for c in items:
        if c["format"] in ("epro", "epro2"):
            pat = "/" + c["file"].lstrip("/")
            if pat not in seen:
                seen.add(pat)
                pats.append(pat)
        else:
            d = (c.get("dir") or "").strip("/")
            if not d:
                for ext in ("*.eprj3", "*.epcb2", "*.esch2", "*.epcb", "*.esch", "*.esym", "*.efoo", "project.json", "pcb/*", "sch/*", "PCB/*", "SHEET/*", "SYMBOL/*", "FOOTPRINT/*"):
                    pat = "/" + ext
                    if pat not in seen:
                        seen.add(pat)
                        pats.append(pat)
            else:
                pat = "/" + d + "/"
                if pat not in seen:
                    seen.add(pat)
                    pats.append(pat)
    return pats


def _check_present(repo_root: Path, c: Dict[str, Any]) -> Tuple[bool, List[str]]:
    exp = _expected_paths(c)
    found = [p for p in exp if (repo_root / p.replace("/", os.sep)).is_file()]
    if c["format"] in ("epro", "epro2"):
        return (len(found) > 0), found
    pcbs = [p for p in (c.get("pcb_files") or []) if (repo_root / p.replace("/", os.sep)).is_file()]
    return (len(pcbs) > 0), found


def clone_one(job: Tuple[int, int, str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    idx, total, repo, items = job
    target = REPOS_DIR / repo.replace("/", "__")
    note = ""
    if not (target.is_dir() and all(_check_present(target, c)[0] for c in items)):
        if not (target / ".git").is_dir():
            ok, err = run_git(
                ["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--sparse",
                 f"https://github.com/{repo}.git", str(target)],
                timeout=120,
            )
            if not ok:
                note = f"clone:{err}"
        if (target / ".git").is_dir():
            pats = _sparse_patterns(items)
            ok_s, err_s = run_git(["sparse-checkout", "set", "--no-cone"] + pats, cwd=target, timeout=90)
            if ok_s:
                ok_c, err_c = run_git(["checkout"], cwd=target, timeout=120)
                if not ok_c:
                    note = f"checkout:{err_c}"
            else:
                note = f"sparse:{err_s}"
            if not all(_check_present(target, c)[0] for c in items):
                run_git(["sparse-checkout", "disable"], cwd=target, timeout=120, tries=1)

    results = []
    ok_n = 0
    for c in items:
        ok_p, found = _check_present(target, c) if target.is_dir() else (False, [])
        if ok_p:
            ok_n += 1
        results.append({
            **c,
            "status": "ok" if ok_p else "missing_or_failed",
            "local_repo": str(target),
            "found_files": len(found),
            "note": "" if ok_p else note[:200],
        })
    print(f"  [clone {idx:2d}/{total}] {repo:52s} | ok={ok_n}/{len(items)} {note[:50] if ok_n < len(items) else ''}", flush=True)
    return results


def main() -> int:
    t0 = time.time()
    all_cands = [json.loads(l) for l in CANDS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    curated = [
        c for c in all_cands
        if c["repo"] in CURATED_REAL_HW_REPOS and c["format"] in ("epro", "epro2", "eprj3", "epcb_unpacked")
    ]
    by_repo: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for c in curated:
        by_repo[c["repo"]].append(c)
    print(f"[jlc-v3-harvest] curated real-hw repos={len(by_repo)} projects={len(curated)}", flush=True)

    jobs = [(i, len(by_repo), r, items) for i, (r, items) in enumerate(sorted(by_repo.items()), 1)]
    clone_results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res_list in ex.map(clone_one, jobs):
            clone_results.extend(res_list)

    (V3_DIR / "clone_v3_real_hw_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clone_results) + "\n", encoding="utf-8"
    )

    # Load existing v2 structural fingerprints so we ONLY count true net-new unique PCBs!
    seen_fp: Set[str] = set()
    if V2_MANIFEST.is_file():
        v2d = json.loads(V2_MANIFEST.read_text(encoding="utf-8"))
        for b in (v2d.get("boards") or {}).values():
            fp = b.get("struct_fp")
            if fp:
                seen_fp.add(fp)
    print(f"[jlc-v3-parse] loaded {len(seen_fp)} existing v2+oshw struct_fps for strict dedup", flush=True)

    ok_projs = [r for r in clone_results if r["status"] == "ok"]
    boards_manifest: Dict[str, Any] = {}
    tier_cnt = collections.Counter()
    reason_cnt = collections.Counter()
    fmt_acc = collections.Counter()
    layer_acc = collections.Counter()
    dup_cnt = parse_err = sch_total_acc = 0

    for rec in ok_projs:
        try:
            pcbs, schs = JNP.load_project(rec)
        except Exception as exc:
            parse_err += 1
            print(f"  [parse-err] {rec['board_id']}: {exc}", flush=True)
            continue
        for b_idx, pcb in enumerate(pcbs):
            fp = JNP._struct_fp(pcb)
            if fp in seen_fp:
                dup_cnt += 1
                continue
            seen_fp.add(fp)
            slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{rec['repo']}_{Path(rec.get('file') or rec.get('dir') or 'root').stem}").strip("_")[:56]
            h4 = hashlib.md5(f"{rec['board_id']}#{b_idx}".encode("utf-8")).hexdigest()[:4]
            bid = f"jlc_{slug}_{h4}"
            q = evaluate_pcb_geometry(
                board_id=bid,
                comps=pcb["components"],
                pads=pcb["pads"],
                tracks=pcb["tracks"],
                vias=pcb["vias"],
                outline=pcb["board_outline_mm"],
                reported_layers=int(pcb.get("copper_layer_count") or 2),
            )
            lcsc_cnt = sum(1 for c in pcb["components"] if re.match(r"^C\d{4,}$", c.get("lcsc_part") or ""))
            q["repo"] = rec["repo"]
            q["license"] = rec["license"]
            q["format"] = rec["format"]
            q["source_board_id"] = rec["board_id"]
            q["sch_sheets"] = len(schs)
            q["lcsc_part_count"] = lcsc_cnt
            q["struct_fp"] = fp
            boards_manifest[bid] = q
            tier_cnt[q["tier"]] += 1
            for rs in q["reasons"]:
                reason_cnt[rs.split("(")[0]] += 1
            if q["accepted"]:
                fmt_acc[rec["format"]] += 1
                layer_acc[q["metrics"]["layers"]] += 1
                sch_total_acc += len(schs)
                bdir = EXPORTS_DIR / bid
                bdir.mkdir(parents=True, exist_ok=True)
                pcb_out = {**pcb, "board_id": bid, "repo": rec["repo"], "license": rec["license"], "format": rec["format"], "geom_quality_tier": q["tier"], "geom_quality_score": q["geom_quality_score"]}
                (bdir / "jlc_pcb_geometry.json").write_text(json.dumps(pcb_out, ensure_ascii=False), encoding="utf-8")
                ir_comps = [{"ref": c["ref"], "value": c["value"], "footprint": c["footprint"], "lcsc_part": c["lcsc_part"], "mpn": c["mpn"]} for c in pcb["components"]]
                (bdir / "jlc_compiled_ir.json").write_text(
                    json.dumps({"board_id": bid, "repo": rec["repo"], "license": rec["license"], "sch_sheets": len(schs), "components": ir_comps}, ensure_ascii=False),
                    encoding="utf-8",
                )

    accepted_boards = [b for b in boards_manifest.values() if b["accepted"]]
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "curated_repos": len(by_repo),
        "cloned_ok_projects": len(ok_projs),
        "cloned_total_projects": len(clone_results),
        "parse_errors": parse_err,
        "dup_vs_v2_or_self": dup_cnt,
        "net_new_unique_pcbs": len(boards_manifest),
        "tier_counts": dict(tier_cnt),
        "accepted_total": len(accepted_boards),
        "accepted_unique_repos": len({b["repo"] for b in accepted_boards}),
        "accepted_by_format": dict(fmt_acc),
        "accepted_layers": {str(k): v for k, v in sorted(layer_acc.items())},
        "accepted_sch_sheets_sum": sch_total_acc,
        "reject_reasons": dict(reason_cnt.most_common(12)),
    }
    (V3_DIR / "jlc_v3_real_hw_quality_manifest.json").write_text(
        json.dumps({"summary": summary, "boards": boards_manifest}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== JLC V3 REAL-HW HARVEST + 4-GATE QUALITY SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("\nAccepted net-new boards:", flush=True)
    for bid, b in sorted(boards_manifest.items(), key=lambda kv: (-kv[1]["metrics"].get("layers", 2), -kv[1]["metrics"].get("comps", kv[1]["metrics"].get("n_comps", 0)))):
        if b["accepted"]:
            m = b["metrics"]
            nc = m.get("comps", m.get("n_comps", 0))
            np = m.get("pads", m.get("n_pads", 0))
            nt = m.get("tracks", m.get("n_tracks", 0))
            print(f"  {b['tier']:4s} | {m.get('layers',2)}L | c={nc:3d} p={np:4d} t={nt:4d} sch={b['sch_sheets']:2d} | {b['license']:14s} | {b['repo']} ({bid})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
