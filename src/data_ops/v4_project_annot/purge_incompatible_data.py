# -*- coding: utf-8 -*-
r"""Permanent Purge of Data Incompatible with BOTH `Apache-2.0` AND `GPL-3.0-only`.

Deletes ONLY data whose SPDX license is **confirmed incompatible** with both license zones:
  - `CERN-OHL-S-2.0`, `CERN-OHL-W-2.0`, `CERN-OHL-1.2`
  - `CC-BY-SA-3.0`, `CC-BY-SA-2.0`
  - `CC-BY-NC-*`, `CC-BY-NC-SA-*`, `AGPL-3.0`, `GPL-2.0-only`

Preserves 100% of:
  - All `Apache-2.0` permissive boards/annotations (`MIT`, `Apache-2.0`, `BSD-*`, `CC0`, `CERN-OHL-P-2.0`, `CC-BY-4.0/3.0`, etc.)
  - All `GPL-3.0`-compatible boards/annotations (`GPL-3.0`, `LGPL-3.0`, `LGPL-2.1`, `CC-BY-SA-4.0`) — moving the
    `11` `CC-BY-SA-4.0` annotations from `annotations_excluded_copyleft/` into `annotations_gpl3_compat/`.
  - Any `UNKNOWN` records in legacy non-indexed packs (never blindly deletes unverified rows).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
for _p in (str(OXME_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import paths as P  # noqa: E402
from build_permissive_pcb_packs import (  # noqa: E402
    build_strict_license_index,
    resolve_spdx,
    slice_macro_csr_split,
)

CONFIRMED_INCOMPAT_SPDX: Set[str] = {
    "CERN-OHL-S-2.0",
    "CERN-OHL-W-2.0",
    "CERN-OHL-1.2",
    "CC-BY-SA-3.0",
    "CC BY-SA 3.0",
    "CC-BY-SA-2.0",
    "CC-BY-NC-4.0",
    "CC-BY-NC-3.0",
    "CC-BY-NC-SA-4.0",
    "CC-BY-NC-SA-3.0",
    "AGPL-3.0",
    "AGPL-3.0-only",
    "GPL-2.0-only",
}


def _is_incompat(spdx: str) -> bool:
    s = str(spdx or "").strip()
    return s in CONFIRMED_INCOMPAT_SPDX or s.startswith("CC-BY-NC") or s.startswith("CERN-OHL-S") or s.startswith("CERN-OHL-W")


def _path_size(p: Path) -> int:
    if p.is_file() or p.is_symlink():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return 0


def _delete_path(p: Path, dry_run: bool) -> int:
    sz = _path_size(p)
    if dry_run:
        return sz
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p, ignore_errors=False)
    elif p.exists() or p.is_symlink():
        p.unlink()
    return sz


def _extract_meta(r: Any) -> Dict[str, Any]:
    if not isinstance(r, dict):
        return {}
    m = r.get("sample", r)
    if not isinstance(m, dict):
        m = {}
    if m is not r:
        merged = dict(m)
        for k in ("board_id", "repo", "license", "license_spdx"):
            if r.get(k) and not merged.get(k):
                merged[k] = r[k]
        return merged
    return m


def _filter_pkl_inplace(
    fp: Path,
    by_bid: Dict[str, str],
    by_repo: Dict[str, str],
    dry_run: bool,
    return_index_map: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[int, int]]]:
    rows = pickle.loads(fp.read_bytes())
    kept: List[Any] = []
    idx_map: Dict[int, int] = {}
    dropped_lic = collections.Counter()

    for old_i, r in enumerate(rows):
        sp = resolve_spdx(_extract_meta(r), by_bid, by_repo)
        if _is_incompat(sp):
            dropped_lic[sp] += 1
        else:
            idx_map[old_i] = len(kept)
            kept.append(r)

    before_bytes = fp.stat().st_size
    if not dry_run and len(kept) < len(rows):
        tmp = fp.with_suffix(".pkl.tmp")
        tmp.write_bytes(pickle.dumps(kept, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, fp)
    after_bytes = fp.stat().st_size if not dry_run else int(before_bytes * (len(kept) / max(1, len(rows))))
    st = {
        "before": len(rows),
        "kept": len(kept),
        "dropped": len(rows) - len(kept),
        "dropped_spdx": dict(dropped_lic),
        "freed_mb": round(max(0, before_bytes - after_bytes) / (1024 * 1024), 2),
    }
    return st, (idx_map if return_index_map else None)


def main() -> int:
    ap = argparse.ArgumentParser(description="Purge all datasets/ artifacts incompatible with BOTH Apache-2.0 and GPL-3.0.")
    ap.add_argument("--execute", action="store_true", help="Actually delete/rewrite files (default is dry-run)")
    args = ap.parse_args()
    dry_run = not bool(args.execute)
    t0 = time.monotonic()

    by_bid, by_repo = build_strict_license_index()
    vc = P.V4_CORPUS_DIR
    ds_root = P.DATASETS_DIR

    lic_p = vc / "license_audit_v4.json"
    lic_obj = json.loads(lic_p.read_text(encoding="utf-8"))
    projs: Dict[str, Any] = lic_obj.get("projects") or {}
    incompat_pids = {pid: info for pid, info in projs.items() if _is_incompat(info.get("license_spdx", ""))}

    man_p = P.DS_SENSE_DIR / "manifest_v2.json"
    man_obj = json.loads(man_p.read_text(encoding="utf-8"))
    man_boards = man_obj.get("boards") or []
    inc_bids = {str(b["board_id"]) for b in man_boards if _is_incompat(b.get("license_spdx", ""))}
    inc_repos_u = {str(b.get("repo") or "").lower().replace("/", "__") for b in man_boards if _is_incompat(b.get("license_spdx", ""))}

    report: Dict[str, Any] = {
        "mode": "DRY_RUN" if dry_run else "EXECUTED",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "confirmed_incompat_spdx": sorted(CONFIRMED_INCOMPAT_SPDX),
        "freed_bytes_fs": 0,
        "sections": {},
    }
    total_freed = 0

    # ------------------------------------------------------------------
    # 1. V4 Project Corpus: annotations_excluded_copyleft -> purge 46, relocate 11 CC-BY-SA-4.0
    # ------------------------------------------------------------------
    excl_dir = vc / "annotations_excluded_copyleft"
    gpl3_compat_dir = vc / "annotations_gpl3_compat"
    n_del_ann, n_keep_gpl3, sz_ann = 0, 0, 0
    if excl_dir.is_dir():
        if not dry_run:
            gpl3_compat_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(excl_dir.iterdir()):
            if not f.is_file():
                continue
            pid = f.stem
            info = projs.get(pid) or {}
            sp = str(info.get("license_spdx") or "").strip()
            if _is_incompat(sp):
                sz_ann += _delete_path(f, dry_run)
                n_del_ann += 1
            else:
                if not dry_run:
                    shutil.move(str(f), str(gpl3_compat_dir / f.name))
                n_keep_gpl3 += 1
        if not dry_run and excl_dir.is_dir() and not any(excl_dir.iterdir()):
            excl_dir.rmdir()
    total_freed += sz_ann
    report["sections"]["v4_annotations_excluded"] = {
        "deleted_incompat": n_del_ann,
        "moved_to_annotations_gpl3_compat": n_keep_gpl3,
        "freed_mb": round(sz_ann / (1024 * 1024), 2),
    }
    print(f"[1] v4 annotations_excluded: deleted={n_del_ann} ({sz_ann/1024/1024:.2f} MB), moved_gpl3_compat={n_keep_gpl3}", flush=True)

    # 2. Stray incompatible entries in v4/annotations, v4/workspaces, v4/validation_logs, v4/gemini_web
    v4_clean_stats = {}
    for sub in ("annotations", "workspaces", "validation_logs", "gemini_web"):
        d = vc / sub
        if not d.is_dir():
            continue
        cnt, sz = 0, 0
        for item in list(d.iterdir()):
            nm, st = item.name, item.stem
            # Strict exact pid match (or pid + '.' / '__' only when exact stem isn't a different valid pid!)
            matched = (nm in incompat_pids) or (st in incompat_pids)
            if not matched and st not in projs:
                for pid in incompat_pids:
                    if nm.startswith(pid + ".") or nm.startswith(pid + "__"):
                        matched = True
                        break
            if matched:
                sz += _delete_path(item, dry_run)
                cnt += 1
        total_freed += sz
        v4_clean_stats[sub] = {"deleted": cnt, "freed_mb": round(sz / (1024 * 1024), 2)}
        print(f"[2] v4/{sub:18s}: deleted={cnt:4d} ({sz/1024/1024:.2f} MB)", flush=True)
    report["sections"]["v4_corpus_dirs"] = v4_clean_stats

    # 3. Prune incompatible projects from v4 active queue / prescreen / license_audit_v4.json
    if not dry_run:
        # Save compact tombstone ledger (IDs + SPDX only, zero copyrighted hardware content!)
        tomb_p = vc / "purged_incompatible_ledger.json"
        tomb_p.write_text(
            json.dumps(
                {
                    "purged_at": report["timestamp"],
                    "v4_projects_purged": {pid: info.get("license_spdx") for pid, info in sorted(incompat_pids.items())},
                    "kicad_v2_boards_purged_count": len(inc_bids),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        lic_obj["projects"] = {pid: info for pid, info in projs.items() if pid not in incompat_pids}
        lic_p.write_text(json.dumps(lic_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        sq_p = vc / "scale_queue.json"
        if sq_p.is_file():
            sq = json.loads(sq_p.read_text(encoding="utf-8"))
            if isinstance(sq, dict) and isinstance(sq.get("queue"), list):
                sq["queue"] = [x for x in sq["queue"] if (x.get("project_id") if isinstance(x, dict) else x) not in incompat_pids]
                sq_p.write_text(json.dumps(sq, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            elif isinstance(sq, list):
                sq = [x for x in sq if (x.get("project_id") if isinstance(x, dict) else x) not in incompat_pids]
                sq_p.write_text(json.dumps(sq, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        ps_p = vc / "prescreen_manifest.jsonl"
        if ps_p.is_file():
            kept_lines = []
            for ln in ps_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                    if str(o.get("project_id") or "") in incompat_pids:
                        continue
                except Exception:
                    pass
                kept_lines.append(ln)
            ps_p.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    print(f"[3] v4 metadata queues pruned: {len(incompat_pids)} incompatible projects removed.", flush=True)

    # 4. Raw KiCad CAD files (`datasets/raw_cad/kicad_raw_v2/{pcb,sch,extra_sch}`)
    kraw = ds_root / "raw_cad" / "kicad_raw_v2"
    kraw_stats = {}
    for sub in ("pcb", "sch", "extra_sch"):
        d = kraw / sub
        if not d.is_dir():
            continue
        cnt, sz = 0, 0
        for p in list(d.iterdir()):
            hit = False
            if sub == "extra_sch":
                hit = p.name.lower() in inc_repos_u
            else:
                nm, st = p.name, p.stem
                if nm in inc_bids or st in inc_bids:
                    hit = True
            if hit:
                sz += _delete_path(p, dry_run)
                cnt += 1
        total_freed += sz
        kraw_stats[sub] = {"deleted": cnt, "freed_mb": round(sz / (1024 * 1024), 2)}
        print(f"[4] raw_cad/kicad_raw_v2/{sub:9s}: deleted={cnt:4d} ({sz/1024/1024:.2f} MB)", flush=True)
    report["sections"]["raw_cad_kicad"] = kraw_stats

    # 5. KiCad render images (`datasets/rag/renders_v1_kicad` & `renders_kicad_w4`)
    rag_stats = {}
    for rname in ("renders_v1_kicad", "renders_kicad_w4"):
        rd = ds_root / "rag" / rname
        if not rd.is_dir():
            continue
        cnt, sz = 0, 0
        for f in list(rd.rglob("*")):
            if not f.is_file():
                continue
            st = f.stem
            hit = (st in inc_bids)
            if not hit:
                parts = st.split("__")
                if len(parts) >= 3:
                    cand = f"{parts[0]}__{parts[1]}__{parts[2].split('_')[0]}"
                    if cand in inc_bids:
                        hit = True
            if hit:
                sz += _delete_path(f, dry_run)
                cnt += 1
        total_freed += sz
        rag_stats[rname] = {"deleted": cnt, "freed_mb": round(sz / (1024 * 1024), 2)}
        print(f"[5] rag/{rname:18s}: deleted={cnt:5d} ({sz/1024/1024:.2f} MB)", flush=True)
    report["sections"]["rag_renders"] = rag_stats

    # 6. Packed datasets (`macro`, `micro`, `sense`, `draft`, `draft_judge`)
    pack_stats: Dict[str, Any] = {}

    # 6a. Macro KiCad bundle (`train`, `val`, `test`)
    mac_p = ds_root / "macro" / "boardflow_macro_v1.pt.gz"
    if mac_p.is_file():
        b_before = mac_p.stat().st_size
        with gzip.open(mac_p, "rb") as f:
            bundle = torch.load(f, map_location="cpu", weights_only=False)
        m_st = {}
        out_b = {}
        for sp in ("train", "val", "test"):
            if sp not in bundle:
                continue
            pack = bundle[sp]
            metas = pack.get("metas") or []
            keep_idx = [i for i, m in enumerate(metas) if not _is_incompat(resolve_spdx(m or {}, by_bid, by_repo))]
            out_b[sp] = slice_macro_csr_split(pack, keep_idx)
            m_st[sp] = {"before": len(metas), "kept": len(keep_idx), "dropped": len(metas) - len(keep_idx)}
        if not dry_run:
            tmp = mac_p.with_suffix(".gz.tmp")
            with tmp.open("wb") as raw_f:
                with gzip.GzipFile(fileobj=raw_f, mode="wb", compresslevel=4, mtime=0) as gz:
                    torch.save(out_b, gz)
            os.replace(tmp, mac_p)
        b_after = mac_p.stat().st_size if not dry_run else b_before
        m_st["freed_mb"] = round(max(0, b_before - b_after) / (1024 * 1024), 2)
        total_freed += max(0, b_before - b_after)
        pack_stats["macro/boardflow_macro_v1.pt.gz"] = m_st
        print(f"[6a] macro/boardflow_macro_v1.pt.gz: {m_st}", flush=True)

    # 6b. Micro layout train/val/test + remap v3_same_l2_prefs.json
    mt_p = ds_root / "micro" / "v3_layout_train.pkl"
    mv_p = ds_root / "micro" / "v3_layout_val.pkl"
    st_mt, tr_idx_map = _filter_pkl_inplace(mt_p, by_bid, by_repo, dry_run, return_index_map=True)
    st_mv, va_idx_map = _filter_pkl_inplace(mv_p, by_bid, by_repo, dry_run, return_index_map=True)
    pack_stats["micro/v3_layout_train.pkl"] = st_mt
    pack_stats["micro/v3_layout_val.pkl"] = st_mv
    print(f"[6b] micro/v3_layout_train.pkl: {st_mt['before']} -> {st_mt['kept']} (-{st_mt['dropped']})", flush=True)
    print(f"[6b] micro/v3_layout_val.pkl  : {st_mv['before']} -> {st_mv['kept']} (-{st_mv['dropped']})", flush=True)

    pref_p = ds_root / "micro" / "v3_same_l2_prefs.json"
    if pref_p.is_file() and tr_idx_map is not None and va_idx_map is not None:
        pobj = json.loads(pref_p.read_text(encoding="utf-8"))
        def _remap(pairs, imap):
            out = []
            for row in pairs or []:
                wi, li = int(row["winner_idx"]), int(row["loser_idx"])
                if wi in imap and li in imap:
                    nr = dict(row)
                    nr["winner_idx"] = imap[wi]
                    nr["loser_idx"] = imap[li]
                    out.append(nr)
            return out
        new_tr = _remap(pobj.get("train_pairs"), tr_idx_map)
        new_va = _remap(pobj.get("val_pairs"), va_idx_map)
        if not dry_run:
            pobj["train_pairs"] = new_tr
            pobj["val_pairs"] = new_va
            pref_p.write_text(json.dumps(pobj, ensure_ascii=False), encoding="utf-8")
        pack_stats["micro/v3_same_l2_prefs.json"] = {
            "train": f"{len(pobj.get('train_pairs') or [])}->{len(new_tr)}",
            "val": f"{len(pobj.get('val_pairs') or [])}->{len(new_va)}",
        }

    # 6c. Remaining .pkl packs (micro test/critic/grpo, sense subgraphs, draft, draft_judge)
    for rel in (
        "micro/v3_layout_test.pkl",
        "micro/v3_critic_routed_train.pkl",
        "micro/v3_critic_routed_val.pkl",
        "micro/grpo/v3_grpo_fixtures_train.pkl",
        "micro/grpo/v3_grpo_fixtures_val.pkl",
        "micro/grpo/v40_grpo_fixtures_3cad_train.pkl",
        "micro/grpo/v40_grpo_fixtures_3cad_val.pkl",
        "sense/train_subgraphs_v2.pkl",
        "sense/val_subgraphs_v2.pkl",
        "sense/test_subgraphs_v2.pkl",
        "draft/layout_v3_train.pkl",
        "draft/layout_v3_val.pkl",
        "draft/layout_v3_test.pkl",
        "draft_judge/critic_3cad_train.pkl",
        "draft_judge/critic_3cad_val.pkl",
        "draft_judge/critic_3cad_test.pkl",
    ):
        fp = ds_root / rel
        if not fp.is_file():
            continue
        st, _ = _filter_pkl_inplace(fp, by_bid, by_repo, dry_run)
        pack_stats[rel] = st
        total_freed += int(st["freed_mb"] * 1024 * 1024)
        print(f"[6c] {rel:42s}: {st['before']:5d} -> {st['kept']:5d} (-{st['dropped']:4d}, freed={st['freed_mb']:.1f} MB)", flush=True)

    # 6d. Prune sense/manifest_v2.json boards list (removing the 1,051 confirmed incompatible boards)
    if not dry_run:
        man_obj["boards"] = [b for b in man_boards if str(b.get("board_id") or "") not in inc_bids]
        man_p.write_text(json.dumps(man_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pack_stats["sense/manifest_v2.json"] = {"before": len(man_boards), "kept": len(man_boards) - len(inc_bids), "dropped": len(inc_bids)}
    print(f"[6d] sense/manifest_v2.json: {len(man_boards)} -> {len(man_boards)-len(inc_bids)} (-{len(inc_bids)})", flush=True)

    report["sections"]["packed_datasets"] = pack_stats
    report["freed_bytes_fs"] = total_freed
    report["freed_gb_approx"] = round(total_freed / (1024 ** 3), 3)
    report["elapsed_sec"] = round(time.monotonic() - t0, 1)

    if not dry_run:
        (vc / "purge_incompatible_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PURGE {report['mode']} COMPLETE] approx freed={report['freed_gb_approx']:.3f} GB in {report['elapsed_sec']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
