"""Strict Deterministic Aesthetic Quality Filter for .kicad_sch Schematics (Improvement 2).

Computes deterministic readability & cleanliness metrics across parsed sheets:
1. orthogonal_wire_ratio >= 0.98
2. comp_overlap_count == 0
3. power_up_gnd_down_ratio >= 0.85
4. wire_crossing_density <= threshold (reject tangled spiderwebs)
5. healthy_connectivity_ratio >= 0.35 (reject detached net-label islands) & 6 <= n_comps <= 120
6. four_way_junction_ratio < 0.05
7. wire_through_body_ratio <= threshold & non-trivial connected sheet

Also emits reports/sch_data_audit_50.md (50 kept vs 20 rejected sheets) and
builds zero-leakage curated manifest grouped strictly by GitHub repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .sch_parser import SchSheetData, parse_kicad_sch_sheet
from .status import update_status

LAB_ROOT = Path(__file__).resolve().parent.parent
GNN_DATA_ROOT = Path(r"e:\rwkk\tools\pcb-gnn-lab\data")


@dataclass
class SheetQualityReport:
    path: str
    board_id: str
    repo: str
    split: str
    sha256_short: str
    struct_fp: str
    n_components: int
    n_nets: int
    n_wire_segs: int
    n_junctions: int
    n_power_syms: int
    n_block_rects: int
    orthogonal_wire_ratio: float
    comp_overlap_count: int
    power_up_gnd_down_ratio: float
    wire_crossing_count: int
    wire_crossing_density: float
    four_way_junction_count: int
    four_way_junction_ratio: float
    healthy_local_nets: int
    total_local_nets: int
    healthy_connectivity_ratio: float
    wire_through_body_count: int
    connected_comp_ratio: float
    aesthetic_score: float
    kept: bool
    reject_reasons: List[str]


def _q(v: float) -> int:
    return int(round(v * 20.0))


def evaluate_sheet_aesthetics(
    sheet: SchSheetData,
    board_id: str = "",
    repo: str = "",
    split: str = "train",
    sha256_short: str = "",
    max_crossing_density: float = 0.85,
    max_wire_through_body_ratio: float = 0.12,
) -> SheetQualityReport:
    """Compute all deterministic aesthetic readability metrics on a parsed SchSheetData."""
    comps = sheet.components
    n_comps = len(comps)
    n_nets = len(sheet.nets)
    n_segs = len(sheet.wire_segs)
    n_juncs = len(sheet.junctions)

    # 1. Orthogonal wire ratio
    n_orth = 0
    h_segs: List[Tuple[int, int, int]] = []  # (y, x0, x1)
    v_segs: List[Tuple[int, int, int]] = []  # (x, y0, y1)
    for x1, y1, x2, y2 in sheet.wire_segs:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx <= 0.05 or dy <= 0.05:
            n_orth += 1
            qx1, qy1 = _q(x1), _q(y1)
            qx2, qy2 = _q(x2), _q(y2)
            if abs(qy1 - qy2) <= 1 and abs(qx1 - qx2) >= 2:
                ym = (qy1 + qy2) // 2
                h_segs.append((ym, min(qx1, qx2), max(qx1, qx2)))
            elif abs(qx1 - qx2) <= 1 and abs(qy1 - qy2) >= 2:
                xm = (qx1 + qx2) // 2
                v_segs.append((xm, min(qy1, qy2), max(qy1, qy2)))
    ortho_ratio = (n_orth / n_segs) if n_segs > 0 else 0.0

    # 2. Component body overlaps
    overlap_count = 0
    for i in range(n_comps):
        ax0, ay0, ax1, ay1 = comps[i].body_bbox
        for j in range(i + 1, n_comps):
            bx0, by0, bx1, by1 = comps[j].body_bbox
            iw = min(ax1, bx1) - max(ax0, bx0)
            ih = min(ay1, by1) - max(ay0, by0)
            if iw > 0.6 and ih > 0.6 and (iw * ih) > 0.6:
                overlap_count += 1

    # 3. Power UP / GND DOWN ratio (excluding PWR_FLAG)
    valid_pwr = [pw for pw in sheet.power_symbols if not pw.is_pwr_flag and (pw.is_power or pw.is_gnd)]
    good_pwr = 0
    for pw in valid_pwr:
        if pw.is_gnd or pw.is_neg_rail:
            if pw.dir_dy > 0.3 and abs(pw.dir_dy) >= abs(pw.dir_dx) * 0.8:
                good_pwr += 1
        elif pw.is_power:
            if pw.dir_dy < -0.3 and abs(pw.dir_dy) >= abs(pw.dir_dx) * 0.8:
                good_pwr += 1
    pwr_ratio = (good_pwr / len(valid_pwr)) if valid_pwr else 1.0

    # 4. Wire crossings (interior H vs V intersections not at junction)
    junc_set: Set[Tuple[int, int]] = {(_q(jx), _q(jy)) for jx, jy in sheet.junctions}
    crossings = 0
    # Index h_segs by bucket or sort by y for fast sweep
    h_segs_sorted = sorted(h_segs, key=lambda t: t[0])
    import bisect
    hy_keys = [t[0] for t in h_segs_sorted]
    for vx, vy0, vy1 in v_segs:
        lo_i = bisect.bisect_right(hy_keys, vy0 + 2)
        hi_i = bisect.bisect_left(hy_keys, vy1 - 2)
        for idx in range(lo_i, hi_i):
            hy, hx0, hx1 = h_segs_sorted[idx]
            if hx0 + 2 < vx < hx1 - 2:
                # Check not near any junction
                near_j = False
                for djx in (-1, 0, 1):
                    for djy in (-1, 0, 1):
                        if (vx + djx, hy + djy) in junc_set:
                            near_j = True
                            break
                    if near_j:
                        break
                if not near_j:
                    crossings += 1
    crossing_density = crossings / max(n_comps, 1)

    # 5. Four-way junction ratio
    four_way = 0
    if n_juncs > 0:
        h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for hy, hx0, hx1 in h_segs:
            h_by_y[hy].append((hx0, hx1))
        for vx, vy0, vy1 in v_segs:
            v_by_x[vx].append((vy0, vy1))
        for jx, jy in sheet.junctions:
            qjx, qjy = _q(jx), _q(jy)
            has_l = has_r = has_u = has_d = False
            for dy in (-1, 0, 1):
                for x0, x1 in h_by_y.get(qjy + dy, ()):
                    if x0 <= qjx - 4 and x1 >= qjx - 1:
                        has_l = True
                    if x1 >= qjx + 4 and x0 <= qjx + 1:
                        has_r = True
            for dx in (-1, 0, 1):
                for y0, y1 in v_by_x.get(qjx + dx, ()):
                    if y0 <= qjy - 4 and y1 >= qjy - 1:
                        has_u = True
                    if y1 >= qjy + 4 and y0 <= qjy + 1:
                        has_d = True
            if has_l and has_r and has_u and has_d:
                four_way += 1
    four_way_ratio = (four_way / n_juncs) if n_juncs > 0 else 0.0

    # 6. Healthy local connectivity ratio (non-power, non-gnd nets with 2..4 comps)
    local_nets = [n for n in sheet.nets if not n.is_power and not n.is_gnd and 2 <= len(n.comp_indices) <= 4]
    healthy_local = sum(1 for n in local_nets if n.policy == "direct_wire")
    healthy_ratio = (healthy_local / len(local_nets)) if local_nets else (1.0 if n_segs >= n_comps else 0.0)

    # 7. Wire-through-component-body check (approximate using endpoint cluster)
    # Build quick pin-cluster membership per component
    comp_cids: List[Set[int]] = [{sp.wire_cluster_id for sp in c.pins} for c in comps]
    # Also map each wire segment endpoint to its component pin cluster if needed
    # Use inset body bbox (by 0.6 mm)
    wtb = 0
    for c_idx, c in enumerate(comps):
        bx0, by0, bx1, by1 = c.body_bbox
        if (bx1 - bx0) < 1.5 or (by1 - by0) < 1.5:
            continue
        ix0, iy0, ix1, iy1 = bx0 + 0.6, by0 + 0.6, bx1 - 0.6, by1 - 0.6
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        # Count segments whose interior crosses (ix0..ix1, iy0..iy1) and do not terminate at a pin of c
        pin_pts = {(_q(sp.x_mm), _q(sp.y_mm)) for sp in c.pins}
        for x1, y1, x2, y2 in sheet.wire_segs:
            if (_q(x1), _q(y1)) in pin_pts or (_q(x2), _q(y2)) in pin_pts:
                continue
            if abs(y1 - y2) <= 0.05:  # horizontal
                if iy0 < y1 < iy1 and min(x1, x2) < ix0 and max(x1, x2) > ix1:
                    wtb += 1
            elif abs(x1 - x2) <= 0.05:  # vertical
                if ix0 < x1 < ix1 and min(y1, y2) < iy0 and max(y1, y2) > iy1:
                    wtb += 1
    wtb_ratio = wtb / max(n_comps, 1)

    # 8. Connected component ratio
    connected_comps = sum(
        1 for c in comps if any(sp.net_name for sp in c.pins)
    )
    conn_comp_ratio = (connected_comps / n_comps) if n_comps > 0 else 0.0

    # Rejection rules
    reasons: List[str] = []
    if n_comps < 6:
        reasons.append(f"too_few_comps({n_comps}<6)")
    if n_comps > 120:
        reasons.append(f"overcrowded_sheet({n_comps}>120)")
    if n_nets < 3 or n_segs < 4:
        reasons.append(f"too_few_wires_or_nets(nets={n_nets},segs={n_segs})")
    if ortho_ratio < 0.98:
        reasons.append(f"non_orthogonal_wires({ortho_ratio:.3f}<0.98)")
    if overlap_count > 0:
        reasons.append(f"component_overlaps({overlap_count}>0)")
    if valid_pwr and pwr_ratio < 0.85:
        reasons.append(f"power_gnd_inverted({pwr_ratio:.3f}<0.85)")
    if crossing_density > max_crossing_density:
        reasons.append(f"high_crossing_density({crossing_density:.2f}>{max_crossing_density})")
    if four_way_ratio >= 0.05:
        reasons.append(f"four_way_junctions({four_way_ratio:.3f}>=0.05)")
    if local_nets and healthy_ratio < 0.35:
        reasons.append(f"label_island_spaghetti({healthy_ratio:.3f}<0.35)")
    if wtb_ratio > max_wire_through_body_ratio:
        reasons.append(f"wire_through_body({wtb_ratio:.2f}>{max_wire_through_body_ratio})")
    if conn_comp_ratio < 0.65:
        reasons.append(f"disconnected_comps({conn_comp_ratio:.2f}<0.65)")

    kept = len(reasons) == 0

    # Continuous readability score in [0, 100]
    score = 100.0
    score -= max(0.0, 0.98 - ortho_ratio) * 200.0
    score -= overlap_count * 15.0
    score -= max(0.0, 1.0 - pwr_ratio) * 40.0
    score -= crossing_density * 15.0
    score -= four_way_ratio * 80.0
    score -= max(0.0, 0.7 - healthy_ratio) * 30.0
    score -= wtb_ratio * 35.0
    if sheet.block_rects:
        score += 3.0  # slight bonus for explicit functional block frames
    score = round(max(0.0, min(100.0, score)), 2)

    # Structural fingerprint for duplicate sheet detection
    cats_sorted = sorted(f"{c.category}:{len(c.pins)}" for c in comps)
    fp_str = f"{n_comps}|{n_nets}|" + ",".join(cats_sorted[:60])
    struct_fp = hashlib.sha256(fp_str.encode("utf-8")).hexdigest()[:16]

    return SheetQualityReport(
        path=sheet.path,
        board_id=board_id,
        repo=repo,
        split=split,
        sha256_short=sha256_short,
        struct_fp=struct_fp,
        n_components=n_comps,
        n_nets=n_nets,
        n_wire_segs=n_segs,
        n_junctions=n_juncs,
        n_power_syms=len(valid_pwr),
        n_block_rects=len(sheet.block_rects),
        orthogonal_wire_ratio=round(ortho_ratio, 4),
        comp_overlap_count=overlap_count,
        power_up_gnd_down_ratio=round(pwr_ratio, 4),
        wire_crossing_count=crossings,
        wire_crossing_density=round(crossing_density, 4),
        four_way_junction_count=four_way,
        four_way_junction_ratio=round(four_way_ratio, 4),
        healthy_local_nets=healthy_local,
        total_local_nets=len(local_nets),
        healthy_connectivity_ratio=round(healthy_ratio, 4),
        wire_through_body_count=wtb,
        connected_comp_ratio=round(conn_comp_ratio, 4),
        aesthetic_score=score,
        kept=kept,
        reject_reasons=reasons,
    )


def _load_split_lookup() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Return (board_to_repo, board_to_split, repo_to_split) from pcb-gnn-lab (read-only)."""
    manifest = json.loads((GNN_DATA_ROOT / "manifest_v2.json").read_text(encoding="utf-8"))
    splits = json.loads((GNN_DATA_ROOT / "splits_v2.json").read_text(encoding="utf-8"))
    board_to_repo = {b["board_id"]: b.get("repo", "") for b in manifest.get("boards", [])}

    board_to_split: Dict[str, str] = {}
    for sp, bids in splits.get("board_splits", {}).items():
        for bid in bids:
            board_to_split[str(bid)] = str(sp)

    repo_to_split: Dict[str, str] = {}
    for sp, repos in splits.get("repo_splits", {}).items():
        for rp in repos:
            repo_to_split[str(rp).lower()] = str(sp)

    # Also enforce v1_test_68 and RL_PCB lock
    v1_splits_p = GNN_DATA_ROOT / "splits.json"
    if v1_splits_p.exists():
        v1 = json.loads(v1_splits_p.read_text(encoding="utf-8"))
        for bid in v1.get("board_splits", {}).get("test", []):
            board_to_split[str(bid)] = "test"
        for rp in v1.get("repo_splits", {}).get("test", []):
            repo_to_split[str(rp).lower()] = "test"
    repo_to_split["lukevassallo/rl_pcb"] = "test"

    return board_to_repo, board_to_split, repo_to_split


def emit_audit_report(
    kept_reports: List[SheetQualityReport],
    rejected_reports: List[SheetQualityReport],
    reason_counts: Counter,
    total_scanned: int,
    out_md: Path,
) -> None:
    """Write reports/sch_data_audit_50.md auditing 50 kept vs 20 rejected sheets."""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    split_counts = Counter(r.split for r in kept_reports)
    kept_repos = len({r.repo.lower() for r in kept_reports if r.repo})
    with_rects = sum(1 for r in kept_reports if r.n_block_rects > 0)

    # Select diverse 50 kept (spread across score bands + splits) and 20 rejected (diverse reasons)
    kept_sorted = sorted(kept_reports, key=lambda r: (-r.aesthetic_score, r.path))
    step_k = max(1, len(kept_sorted) // 50)
    sample_kept = [kept_sorted[i] for i in range(0, len(kept_sorted), step_k)][:50]

    sample_rej: List[SheetQualityReport] = []
    seen_primary_reason: Dict[str, int] = defaultdict(int)
    for r in rejected_reports:
        prim = r.reject_reasons[0].split("(")[0] if r.reject_reasons else "other"
        if seen_primary_reason[prim] < 4:
            sample_rej.append(r)
            seen_primary_reason[prim] += 1
        if len(sample_rej) >= 20:
            break
    if len(sample_rej) < 20:
        for r in rejected_reports:
            if r not in sample_rej:
                sample_rej.append(r)
            if len(sample_rej) >= 20:
                break

    lines: List[str] = [
        "# Schematic Aesthetic Quality Audit (`sch_data_audit_50.md`)",
        "",
        f"- **Total `.kicad_sch` files scanned**: {total_scanned}",
        f"- **Strictly kept clean sheets**: **{len(kept_reports)}** (across {kept_repos} unique repos; {with_rects} sheets with explicit rectangle block frames)",
        f"- **Split distribution (zero repo leakage)**: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}",
        f"- **Rejected sheets**: {len(rejected_reports)}",
        "",
        "## Rejection Reason Breakdown",
        "| Primary Rejection Rule | Count |",
        "|---|---|",
    ]
    for k, v in reason_counts.most_common():
        lines.append(f"| `{k}` | {v} |")

    lines.extend([
        "",
        "## Sample 50 Kept High-Aesthetic Sheets",
        "| # | Split | Sheet | Comps | Nets | Ortho | Overlaps | PwrUp/GndDn | Cross/Comp | 4-Way | LocalWire | WTB | Score |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for idx, r in enumerate(sample_kept, 1):
        nm = Path(r.path).name
        lines.append(
            f"| {idx} | {r.split} | `{r.repo}` / `{nm}` | {r.n_components} | {r.n_nets} | "
            f"{r.orthogonal_wire_ratio:.3f} | {r.comp_overlap_count} | {r.power_up_gnd_down_ratio:.2f} | "
            f"{r.wire_crossing_density:.2f} | {r.four_way_junction_ratio:.3f} | {r.healthy_connectivity_ratio:.2f} | "
            f"{r.wire_through_body_count} | **{r.aesthetic_score:.1f}** |"
        )

    lines.extend([
        "",
        "## Sample 20 Rejected Messy / Broken Sheets",
        "| # | Split | Sheet | Comps | Nets | Primary Reject Reasons |",
        "|---|---|---|---|---|---|",
    ])
    for idx, r in enumerate(sample_rej, 1):
        nm = Path(r.path).name
        rs = "; ".join(r.reject_reasons[:3])
        lines.append(f"| {idx} | {r.split} | `{r.repo}` / `{nm}` | {r.n_components} | {r.n_nets} | `{rs}` |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_filter(limit: int = 0) -> Dict[str, Any]:
    t0 = time.time()
    update_status("stage1_2_scanning_and_filtering", sheets_parsed=0, sheets_aesthetic_kept=0)

    board_to_repo, board_to_split, repo_to_split = _load_split_lookup()
    sch_dirs = [GNN_DATA_ROOT / "raw_v2_sch"]
    extra_dir = LAB_ROOT / "data" / "extra_sch"
    if extra_dir.exists():
        sch_dirs.append(extra_dir)

    all_files: List[Tuple[Path, str]] = []  # (path, source_tag)
    for d in sch_dirs:
        if not d.exists():
            continue
        tag = "extra" if "extra_sch" in str(d) else "raw_v2"
        for p in sorted(d.rglob("*.kicad_sch")):
            all_files.append((p, tag))

    if limit > 0:
        all_files = all_files[:limit]

    kept_reports: List[SheetQualityReport] = []
    rejected_reports: List[SheetQualityReport] = []
    reason_counts: Counter = Counter()
    seen_sha: Set[str] = set()
    # Prevent duplicate struct_fp across train/val vs test
    test_fps: Set[str] = set()
    train_val_fps: Set[str] = set()

    # Collect test sheets first or partition cleanly after scanning
    raw_reports: List[SheetQualityReport] = []
    parse_errors = 0

    for i, (fpath, src_tag) in enumerate(all_files, 1):
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
            sha_short = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
            if sha_short in seen_sha:
                continue
            seen_sha.add(sha_short)

            if src_tag == "raw_v2":
                bid = fpath.relative_to(GNN_DATA_ROOT / "raw_v2_sch").parts[0]
                repo = board_to_repo.get(bid, bid.split("__")[0].replace("_", "/", 1))
                sp = repo_to_split.get(repo.lower()) or board_to_split.get(bid, "train")
            else:
                # extra_sch/<org>__<repo>/...
                rel_p = fpath.relative_to(LAB_ROOT / "data" / "extra_sch").parts[0]
                bid = rel_p
                repo = rel_p.replace("__", "/", 1)
                if repo.lower() in repo_to_split:
                    sp = repo_to_split[repo.lower()]
                else:
                    h_repo = int(hashlib.md5(repo.lower().encode("utf-8")).hexdigest(), 16)
                    sp = "val" if (h_repo % 8 == 0) else "train"

            sheet = parse_kicad_sch_sheet(fpath, text=text)
            if sheet is None:
                parse_errors += 1
                continue
            rep = evaluate_sheet_aesthetics(sheet, board_id=bid, repo=repo, split=sp, sha256_short=sha_short)
            raw_reports.append(rep)
        except Exception:
            parse_errors += 1

        if i % 500 == 0:
            kept_so_far = sum(1 for r in raw_reports if r.kept)
            update_status(
                "stage1_2_scanning_and_filtering",
                sheets_parsed=len(raw_reports),
                sheets_aesthetic_kept=kept_so_far,
                extra={"scanned_files": i, "total_files": len(all_files), "parse_errors": parse_errors},
            )
            print(f"[{i}/{len(all_files)}] parsed={len(raw_reports)} kept={kept_so_far} err={parse_errors}")

    # Enforce zero structural fingerprint leakage across test vs train/val
    for r in raw_reports:
        if r.kept and r.split == "test":
            test_fps.add(r.struct_fp)
    for r in raw_reports:
        if r.kept:
            if r.split != "test" and r.struct_fp in test_fps:
                r.kept = False
                r.reject_reasons.append("struct_fp_matched_test_split")
            else:
                if r.split != "test":
                    train_val_fps.add(r.struct_fp)

        if r.kept:
            kept_reports.append(r)
        else:
            rejected_reports.append(r)
            for rs in r.reject_reasons:
                reason_counts[rs.split("(")[0]] += 1

    # Double-check zero repo leakage
    tv_repos = {r.repo.lower() for r in kept_reports if r.split in ("train", "val") and r.repo}
    te_repos = {r.repo.lower() for r in kept_reports if r.split == "test" and r.repo}
    assert not (tv_repos & te_repos), f"Repo leakage detected: {tv_repos & te_repos}"

    # Build curated manifest + select test_bench_50 (top 50 diverse high-aesthetic unseen test sheets!)
    test_kept = sorted([r for r in kept_reports if r.split == "test"], key=lambda r: (-r.aesthetic_score, r.path))
    bench_50_paths: List[str] = []
    seen_bench_repos: Set[str] = set()
    # First pass: at most 1 per test repo for maximum repo diversity across 50 sheets
    for r in test_kept:
        if 10 <= r.n_components <= 90 and r.repo.lower() not in seen_bench_repos:
            bench_50_paths.append(r.path)
            seen_bench_repos.add(r.repo.lower())
        if len(bench_50_paths) >= 50:
            break
    if len(bench_50_paths) < 50:
        for r in test_kept:
            if r.path not in bench_50_paths and 8 <= r.n_components <= 100:
                bench_50_paths.append(r.path)
            if len(bench_50_paths) >= 50:
                break

    curated_dir = LAB_ROOT / "data"
    curated_dir.mkdir(parents=True, exist_ok=True)
    curated_manifest = {
        "total_scanned": len(raw_reports),
        "total_kept": len(kept_reports),
        "total_rejected": len(rejected_reports),
        "parse_errors": parse_errors,
        "split_counts": dict(Counter(r.split for r in kept_reports)),
        "reason_counts": dict(reason_counts),
        "test_bench_50": bench_50_paths,
        "kept_sheets": [asdict(r) for r in kept_reports],
    }
    manifest_out = curated_dir / "curated_sheets.json"
    manifest_out.write_text(json.dumps(curated_manifest, indent=2), encoding="utf-8")

    audit_md = LAB_ROOT / "reports" / "sch_data_audit_50.md"
    emit_audit_report(kept_reports, rejected_reports, reason_counts, len(raw_reports), audit_md)

    elapsed = round(time.time() - t0, 1)
    update_status(
        "stage2_aesthetic_filter_done",
        sheets_parsed=len(raw_reports),
        sheets_aesthetic_kept=len(kept_reports),
        extra={
            "split_counts": curated_manifest["split_counts"],
            "test_bench_50_count": len(bench_50_paths),
            "filter_elapsed_s": elapsed,
        },
    )
    print(
        f"DONE in {elapsed}s: scanned={len(raw_reports)}, kept={len(kept_reports)}, "
        f"rejected={len(rejected_reports)}, splits={curated_manifest['split_counts']}, "
        f"bench_50={len(bench_50_paths)}"
    )
    print("Top rejection reasons:", reason_counts.most_common(12))
    return curated_manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run_filter(limit=args.limit)
