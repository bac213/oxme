# -*- coding: utf-8 -*-
r"""OXME v1.0.0 Clean-Cut Dual-License From-Scratch Colab GPU Orchestrator.

Trains complete 7-canonical-model (9-job) From-Scratch suites for strictly isolated license zones:
  - `--zone apache2` (`oxme_v1_apache2`, `models/v1_runs/apache2/`):
      100% pure-permissive (`Apache-2.0`), ZERO copyleft/SA boards, ZERO legacy weights/DAgger.
  - `--zone gpl3`    (`oxme_v1_gpl3`, `models/v1_runs/gpl3/`):
      Clean GPL-3.0-compatible (`Permissive + GPL-3.0/LGPL/CC-BY-SA-4.0`), ZERO CERN-OHL-S/W/1.2,
      ZERO CC-BY-SA-3.0, ZERO legacy weights/DAgger — runs in a completely fresh, separate Colab VM!
  - `--zone both`: runs `apache2` end-to-end (stops VM), then runs `gpl3` end-to-end (stops VM).

Dual-Lane A100/L4 Execution (auto drops to 1 safe lane if VRAM < 22 GB e.g. T4):
  Lane A (SCH + Sense + Macro):
    1. `sense_v1_scratch`       (`SubcircuitGPSv2`, 36ep + 4ep Stage-2, NorMuon + PriorSafeFAMO)
    2. `draft_v1_scratch`       (`SchLayoutGPS v3.5`, 52d, 45ep, NorMuon + PriorSafeFAMO)
    3. `draft_judge_v1_scratch` (`SchCriticGNN v4`, 36d, 32ep + 3-branch WARM, Bench-40 calibrated)
    4. `macro_v1_scratch`       (`BoardFlow-HG v2.5`, B1 60ep + B2 20ep, 3-CAD)
  Lane B (Micro Clean-Room Chain: native Linux Rust build -> SFT -> Guard & NFT RL -> Micro-Judge Bal & Cu):
    5. `micro_v1_base_scratch`  (`Micro v4.0` SFT 90ep + real-Rust ROUTE3D selection)
    6. `micro_v1_guard_scratch` (`Micro v4.2` GRPO-Guard RL, 0 legacy DAgger, harvests clean R6)
    7. `micro_v1_nft_scratch`   (`Micro v4.2` DiffusionNFT RL, 0 legacy DAgger, harvests clean R6)
    8. `mj_v1_bal_scratch`      (`VeriHGN v3.2` Balanced + WARM on clean-room R6 + 3-CAD)
    9. `mj_v1_cu_scratch`       (`VeriHGN v3.2` Copper + WARM on clean-room R6 + 3-CAD)
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
if str(OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(OXME_ROOT))
import paths as P  # noqa: E402


@dataclass(frozen=True)
class V1Job:
    name: str
    lane: str  # "A" (Sense/Draft/DraftJudge/Macro) or "B" (Micro SFT->RL->Judge)
    expected_onnx: str
    cmd: str
    pre_hook: str = ""


def _ensure_colab_proxy_env() -> Dict[str, str]:
    """Ensure Colab subprocesses inherit existing proxy vars or optional `OXME_LOCAL_PROXY`."""
    env = dict(os.environ)
    if not env.get("HTTPS_PROXY") and not env.get("https_proxy"):
        local_proxy = env.get("OXME_LOCAL_PROXY", "").strip()
        if local_proxy:
            env["HTTPS_PROXY"] = local_proxy
            env["HTTP_PROXY"] = local_proxy
    return env


def _zone_paths(zone: str) -> Dict[str, Path | str]:
    if zone == "apache2":
        return {
            "zone": "apache2",
            "session_default": "oxme_v1_apache2",
            "remote_root": "/content/v1_apache2",
            "tp_root": P.V4_EXPORTS_DIR / "training_packs",
            "pcb_root": P.V4_EXPORTS_DIR / "permissive_pcb",
            "pcb_manifest": "permissive_pcb_audit_manifest.json",
            "out_root": P.V1_APACHE2_OUT_DIR,
            "logs_root": P.V1_APACHE2_LOGS_DIR,
            "bundles_root": P.V1_BUNDLES_DIR / "apache2",
        }
    if zone == "gpl3":
        return {
            "zone": "gpl3",
            "session_default": "oxme_v1_gpl3",
            "remote_root": "/content/v1_gpl3",
            "tp_root": P.V4_EXPORTS_DIR / "training_packs_gpl3",
            "pcb_root": P.V4_EXPORTS_DIR / "gpl3_clean_pcb",
            "pcb_manifest": "gpl3_pcb_audit_manifest.json",
            "out_root": P.V1_GPL3_OUT_DIR,
            "logs_root": P.V1_GPL3_LOGS_DIR,
            "bundles_root": P.V1_BUNDLES_DIR / "gpl3",
        }
    raise ValueError(f"Unsupported zone: {zone}")


def _collect_py_dir(src_dir: Path, arc_prefix: str) -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    for p in sorted(src_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(src_dir).as_posix()
        out.append((p, f"{arc_prefix}/{rel}"))
    return out


def _collect_rust_slim(eda_core: Path, arc_prefix: str) -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    skip_dirs = {"target", ".git", "__pycache__", "node_modules"}
    for p in sorted(eda_core.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(eda_core).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        out.append((p, f"{arc_prefix}/{'/'.join(rel_parts)}"))
    return out


def _collect_dir_all(src_dir: Path, arc_prefix: str) -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    for p in sorted(src_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src_dir).as_posix()
            out.append((p, f"{arc_prefix}/{rel}"))
    return out


def _write_tar(tar_path: Path, files: List[Tuple[Path, str]]) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".gz.tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=3) as tf:
        seen = set()
        for src, arc in files:
            if not src.is_file():
                raise FileNotFoundError(f"Missing required v1 bundle file: {src}")
            if arc in seen:
                continue
            seen.add(arc)
            tf.add(src, arcname=arc)
    os.replace(tmp, tar_path)
    mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"  [V1 PACK] {tar_path.name}: {len(seen)} files ({mb:.1f} MB)", flush=True)
    return tar_path


def pack_v1_zone_bundles(
    zone: str,
    pending_names: Sequence[str],
) -> Dict[str, Path]:
    """Pack strictly zone-isolated code + datasets (ZERO legacy checkpoints!)."""
    zp = _zone_paths(zone)
    tp_root = Path(zp["tp_root"])
    pcb_root = Path(zp["pcb_root"])
    out_root = Path(zp["out_root"])
    bundles_root = Path(zp["bundles_root"])

    pcb_man = pcb_root / str(zp["pcb_manifest"])
    if not pcb_man.is_file():
        raise FileNotFoundError(f"Missing {pcb_man}; run build_permissive_pcb_packs.py --zone {zone} first!")
    tp_man = tp_root / "v4_training_packs_manifest.json"
    if not tp_man.is_file():
        raise FileNotFoundError(f"Missing {tp_man}; run export_v4_training_packs.py --zone {zone} first!")

    need_sense = "sense_v1_scratch" in pending_names
    need_draft = "draft_v1_scratch" in pending_names
    need_dj = "draft_judge_v1_scratch" in pending_names
    need_macro = "macro_v1_scratch" in pending_names
    need_micro = any(
        n in pending_names
        for n in ("micro_v1_base_scratch", "micro_v1_guard_scratch", "micro_v1_nft_scratch", "mj_v1_bal_scratch", "mj_v1_cu_scratch")
    )
    need_rust = any(n in pending_names for n in ("micro_v1_base_scratch", "micro_v1_guard_scratch", "micro_v1_nft_scratch"))

    out: Dict[str, Path] = {}

    # 1. Code + Rust + metadata (ZERO legacy .pt weights!)
    code_files: List[Tuple[Path, str]] = []
    code_files += _collect_py_dir(P.V4_PIPELINES_DIR / "common", "pipelines/v4/common")
    code_files += _collect_py_dir(P.V4_PIPELINES_DIR / "draft_sense", "pipelines/v4/draft_sense")
    code_files += _collect_py_dir(P.V4_PIPELINES_DIR / "draft_judge", "pipelines/v4/draft_judge")
    code_files += _collect_py_dir(P.V4_PIPELINES_DIR / "micro", "pipelines/v4/micro")
    code_files += _collect_py_dir(P.V4_PIPELINES_DIR / "micro_judge", "pipelines/v4/micro_judge")
    code_files.append((P.V4_PIPELINES_DIR / "__init__.py", "pipelines/v4/__init__.py"))
    code_files += _collect_py_dir(P.PIPELINES_DIR / "draft_sense", "pipelines/draft_sense")
    code_files += _collect_py_dir(P.PIPELINES_DIR / "draft_judge", "pipelines/draft_judge")
    code_files += _collect_py_dir(P.PIPELINES_DIR / "macro", "pipelines/macro")
    code_files += _collect_py_dir(P.PIPELINES_DIR / "micro", "pipelines/micro")
    code_files += _collect_py_dir(P.PIPELINES_DIR / "micro_judge", "pipelines/micro_judge")
    code_files += _collect_py_dir(P.CORE_DRAFT_V3_SRC, "v3_src")
    code_files += _collect_py_dir(P.CORE_SENSE_DIR / "src", "pcb-gnn-lab/src")
    code_files += _collect_py_dir(P.CORE_MACRO_DIR, "pcb-macro-lab")
    code_files += _collect_py_dir(P.CORE_MICRO_DIR, "pcb-layout-gen-lab")
    code_files.append((P.V4_CORPUS_DIR / "license_audit_v4.json", "data/license_audit_v4.json"))
    gold_p = tp_root / "sense_v3_gold" / "v4_sense_gold_overrides.json"
    if gold_p.is_file():
        code_files.append((gold_p, "data/v4_sense_gold_overrides.json"))
    for cand_p, arc in [
        (P.DS_RAG_V3_OUT_DIR / "rag_manifest.jsonl", "data/rag_manifest.jsonl"),
        (P.DS_RAG_DIR / "codex_visual_audit_boards.json", "data/codex_visual_audit_boards.json"),
    ]:
        if cand_p.is_file():
            code_files.append((cand_p, arc))
    if need_rust:
        code_files += _collect_rust_slim(P.APP_EDA_CORE_DIR, "eda-core")
    out["code_rust"] = _write_tar(bundles_root / f"v1_{zone}_code_rust.tar.gz", code_files)

    # 2. Sense dataset
    if need_sense:
        sense_files: List[Tuple[Path, str]] = [
            (P.DS_SENSE_DIR / "manifest_v2.json", "sense_data/manifest_v2.json"),
            (P.DS_SENSE_DIR / "train_subgraphs_v2.pkl", "sense_data/train_subgraphs_v2.pkl"),
            (P.DS_SENSE_DIR / "val_subgraphs_v2.pkl", "sense_data/val_subgraphs_v2.pkl"),
            (P.DS_SENSE_DIR / "test_subgraphs_v2.pkl", "sense_data/test_subgraphs_v2.pkl"),
            (P.DS_SENSE_DIR / "ad_sense_train_v22.pkl", "sense_data/ad_sense_train_v22.pkl"),
            (P.DS_SENSE_DIR / "ad_sense_val_v22.pkl", "sense_data/ad_sense_val_v22.pkl"),
            (P.DS_SENSE_DIR / "jlc_sense_train_v2.pkl", "sense_data/jlc_sense_train_v2.pkl"),
            (P.DS_SENSE_DIR / "jlc_sense_val_v2.pkl", "sense_data/jlc_sense_val_v2.pkl"),
            (P.DS_SENSE_DIR / "external_45_subgraphs_v2.pkl", "sense_data/external_45_subgraphs_v2.pkl"),
        ]
        out["data_sense"] = _write_tar(bundles_root / f"v1_{zone}_data_sense.tar.gz", sense_files)

    # 3. Draft + Draft-Judge datasets (Bench-40 calibrated!)
    if need_draft:
        dr_dir = tp_root / "draft_v35"
        dr_files: List[Tuple[Path, str]] = []
        for cad in ("kicad", "ad26", "jlc"):
            for sp in ("train", "val", "test"):
                dr_files.append((dr_dir / f"v4_draft_{cad}_{sp}.pkl", f"draft_data/v4_draft_{cad}_{sp}.pkl"))
        out["data_draft"] = _write_tar(bundles_root / f"v1_{zone}_data_draft.tar.gz", dr_files)

    if need_dj:
        dj_dir = tp_root / "draft_judge_v4"
        dj_files: List[Tuple[Path, str]] = [
            (dj_dir / "v4_critic_3cad_train.pkl", "dj_data/v4_critic_3cad_train.pkl"),
            (dj_dir / "v4_critic_3cad_val.pkl", "dj_data/v4_critic_3cad_val.pkl"),
            (dj_dir / "v4_critic_3cad_test.pkl", "dj_data/v4_critic_3cad_test.pkl"),
            (dj_dir / "v4_critic_prefs.pkl", "dj_data/v4_critic_prefs.pkl"),
        ]
        out["data_dj"] = _write_tar(bundles_root / f"v1_{zone}_data_dj.tar.gz", dj_files)

    # 4. Macro + Micro zone-filtered clean-room datasets
    if need_macro:
        macro_files = _collect_dir_all(pcb_root / "macro", "data_macro")
        macro_files.append((pcb_man, f"data_macro/{pcb_man.name}"))
        out["data_macro"] = _write_tar(bundles_root / f"v1_{zone}_data_macro.tar.gz", macro_files)

    if need_micro:
        micro_files: List[Tuple[Path, str]] = []
        micro_files += _collect_dir_all(pcb_root / "micro", "data_micro")
        micro_files += _collect_dir_all(pcb_root / "dagger_hist", "dagger_hist")
        micro_files += _collect_dir_all(pcb_root / "dagger5", "dagger5")
        micro_files.append((pcb_man, f"data_micro/{pcb_man.name}"))
        out["data_micro"] = _write_tar(bundles_root / f"v1_{zone}_data_micro.tar.gz", micro_files)

    # 5. Clean-room same-zone resume helper (ONLY carries forward already-completed v1 outputs from THIS zone!)
    resume_files: List[Tuple[Path, str]] = []
    need_sft_ckpt = any(n in pending_names for n in ("micro_v1_guard_scratch", "micro_v1_nft_scratch"))
    if need_sft_ckpt and "micro_v1_base_scratch" not in pending_names:
        sft_pt = out_root / "micro_v1_base_scratch" / "micro_v40_base_scratch.pt"
        if sft_pt.is_file():
            resume_files.append((sft_pt, "out/micro_v1_base_scratch/micro_v40_base_scratch.pt"))
    need_r6 = any(n in pending_names for n in ("mj_v1_bal_scratch", "mj_v1_cu_scratch"))
    if need_r6:
        for rl_name in ("micro_v1_guard_scratch", "micro_v1_nft_scratch"):
            if rl_name not in pending_names:
                rl_dir = out_root / rl_name
                if rl_dir.is_dir():
                    for fp in sorted(rl_dir.glob("dagger_r6_*.pkl")):
                        resume_files.append((fp, f"out/{rl_name}/{fp.name}"))
    if resume_files:
        out["resume_same_zone"] = _write_tar(bundles_root / f"v1_{zone}_resume.tar.gz", resume_files)

    return out


def build_v1_jobs(zone: str, rust_workers: int = 8, max_rl_wall: int = 3000) -> List[V1Job]:
    zp = _zone_paths(zone)
    r = str(zp["remote_root"])
    out_r = f"{r}/out"
    eda_cli = f"{r}/eda-core/target/release/eda-core-cli"

    sense_py = f"{r}/pipelines/v4/draft_sense/train_sense_v3.py"
    draft_py = f"{r}/pipelines/v4/draft_sense/train_draft_v35.py"
    dj_py = f"{r}/pipelines/v4/draft_judge/train_draft_judge_v4.py"
    macro_py = f"{r}/pipelines/macro/train_macro_v25.py"
    sft_py = f"{r}/pipelines/micro/train_micro_v40_mix_dflow.py"
    rl_py = f"{r}/pipelines/v4/micro/train_micro_v42.py"
    mj_py = f"{r}/pipelines/v4/micro_judge/train_micro_judge_v4.py"

    sft_ckpt = f"{out_r}/micro_v1_base_scratch/micro_v40_base_scratch.pt"
    sync_r6_hook = (
        f"mkdir -p {r}/clean_dagger6 && "
        f"cp -f {out_r}/micro_v1_*/dagger_r6_*.pkl {r}/clean_dagger6/ 2>/dev/null || true"
    )

    rl_common = (
        f"python3 -u {rl_py} --init-ckpt {sft_ckpt} "
        f"--data-dir {r}/data_micro --grpo-dir {r}/data_micro/grpo "
        f'--dagger2-pkl "" --dagger3-pkl "" '
        f"--eda-cli {eda_cli} --rust-workers {rust_workers} "
        f"--outer-steps 120 --eval-every 20 --conds-per-step 4 --group-size 8 "
        f"--k-steps 10 --unmask-steps 7 --alpha-wl 0.55 --jlc-upsample 2 "
        f"--max-wall-sec {max_rl_wall} --harvest-dagger6 --device cuda"
    )
    mj_common = (
        f"python3 -u {mj_py} --layout-lab-dir {r}/pcb-layout-gen-lab "
        f"--data-dir {r}/data_micro --dagger-hist-dir {r}/dagger_hist "
        f"--dagger5-dir {r}/dagger5 --dagger6-dir {r}/clean_dagger6 "
        f"--track scratch --use-normuon --num-layers 3 "
        f"--epochs 20 --steps-per-epoch 110 --boards-per-batch 8 --k-group 8 "
        f"--defect-pos-weight 6.0 --warm-branches 3 --warm-epochs 6 --jlc-upsample 2 --device cuda"
    )

    return [
        # ---------------- Lane A: Sense + Draft + Draft-Judge + Macro (100% From-Scratch) ----------------
        V1Job(
            name="sense_v1_scratch",
            lane="A",
            expected_onnx="subcircuit_gnn.onnx",
            cmd=(
                f"python3 -u {sense_py} --track scratch --device cuda --use-normuon --use-famo "
                f"--base {r} --sense-data-dir {r}/sense_data "
                f"--v4-gold-json {r}/data/v4_sense_gold_overrides.json "
                f"--license-audit-json {r}/data/license_audit_v4.json --license-zone {zone} "
                f"--epochs 36 --stage2-head-epochs 4 --jlc-upsample 2 "
                f"--export-embeddings-for-index {out_r}/sense_v1_scratch/sense_v1_scratch_trainval_embeddings.npz "
                f"--out-dir {out_r}/sense_v1_scratch"
            ),
        ),
        V1Job(
            name="draft_v1_scratch",
            lane="A",
            expected_onnx="sch_layout_gps_v35.onnx",
            cmd=(
                f"python3 -u {draft_py} --track scratch --device cuda --use-normuon --use-famo "
                f"--v3-src-parent {r} --data-dir {r}/draft_data "
                f"--epochs 45 --early-stop-patience 10 --early-stop-min-ep 14 --jlc-upsample 2 "
                f"--out-dir {out_r}/draft_v1_scratch"
            ),
        ),
        V1Job(
            name="draft_judge_v1_scratch",
            lane="A",
            expected_onnx="sch_critic_gnn_v4.onnx",
            cmd=(
                f"python3 -u {dj_py} --track scratch --device cuda --use-normuon "
                f"--data-dir {r}/dj_data --v3-src-parent {r} "
                f"--epochs 32 --warm-branches 3 --warm-epochs 4 --jlc-upsample 2 "
                f"--out-dir {out_r}/draft_judge_v1_scratch"
            ),
        ),
        V1Job(
            name="macro_v1_scratch",
            lane="A",
            expected_onnx="boardflow_hg_v21_sch_compact.onnx",
            cmd=(
                f"python3 -u {macro_py} --track scratch "
                f"--data-dir {r}/data_macro --macro-lab-dir {r}/pcb-macro-lab "
                f"--b1-epochs 60 --b2-epochs 20 --jlc-upsample 2 --device cuda "
                f"--out-dir {out_r}/macro_v1_scratch"
            ),
        ),
        # ---------------- Lane B: Micro Clean-Room Chain (SFT -> Guard + NFT RL -> Judge Bal + Cu) ----------------
        V1Job(
            name="micro_v1_base_scratch",
            lane="B",
            expected_onnx="micro_v40_base_scratch.onnx",
            cmd=(
                f"python3 -u {sft_py} --stage sft_scratch --track scratch "
                f"--data-dir {r}/data_micro "
                f"--ad-micro-pkl {r}/data_micro/ad_micro_train_v22_5gate.pkl "
                f"--jlc-train-pkl {r}/data_micro/jlc_micro_train_v2.pkl "
                f"--jlc-val-pkl {r}/data_micro/jlc_micro_val_v2.pkl "
                f"--codex-audit {r}/data_micro/_no_audit.json "
                f"--blind200-pkl {r}/data_micro/_no_blind200.pkl "
                f"--grpo-dir {r}/data_micro/grpo "
                f"--eda-cli {eda_cli} --rust-workers {rust_workers} "
                f"--sft-epochs 90 --jlc-upsample 2 --device cuda "
                f"--out-dir {out_r}/micro_v1_base_scratch"
            ),
        ),
        V1Job(
            name="micro_v1_guard_scratch",
            lane="B",
            expected_onnx="micro_v1_guard_scratch.onnx",
            cmd=(
                f"{rl_common} --rl-mode grpo_guard "
                f"--out-dir {out_r}/micro_v1_guard_scratch --out-prefix micro_v1_guard_scratch"
            ),
        ),
        V1Job(
            name="micro_v1_nft_scratch",
            lane="B",
            expected_onnx="micro_v1_nft_scratch.onnx",
            cmd=(
                f"{rl_common} --rl-mode diffusion_nft --eta-max 0.85 "
                f"--out-dir {out_r}/micro_v1_nft_scratch --out-prefix micro_v1_nft_scratch"
            ),
        ),
        V1Job(
            name="mj_v1_bal_scratch",
            lane="B",
            expected_onnx="mj_v1_bal_scratch.onnx",
            pre_hook=sync_r6_hook,
            cmd=(
                f"{mj_common} --objective balanced "
                f"--out-dir {out_r}/mj_v1_bal_scratch --out-prefix mj_v1_bal_scratch"
            ),
        ),
        V1Job(
            name="mj_v1_cu_scratch",
            lane="B",
            expected_onnx="mj_v1_cu_scratch.onnx",
            pre_hook=sync_r6_hook,
            cmd=(
                f"{mj_common} --objective copper "
                f"--out-dir {out_r}/mj_v1_cu_scratch --out-prefix mj_v1_cu_scratch"
            ),
        ),
    ]


def _run_cmd(cmd: List[str], timeout: int = 120) -> Tuple[int, str]:
    env = _ensure_colab_proxy_env()
    try:
        cp = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env,
        )
        return cp.returncode, cp.stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return 124, out + f"\n[TIMEOUT {timeout}s]"


def _colab_cmd(cfg_path: Path, *args: str) -> List[str]:
    return ["colab", "--config", str(cfg_path), *args]


def _colab_retry(cmd: List[str], timeout: int = 180, retries: int = 6) -> Tuple[int, str]:
    rc, out = 1, ""
    for attempt in range(retries):
        rc, out = _run_cmd(cmd, timeout=timeout)
        if rc == 0:
            return rc, out
        if any(tok in out for tok in ("401 Unauthorized", "403 Forbidden", "InvalidGrantError")):
            return rc, out
        wait = min(30, 4 * (attempt + 1))
        tail_msg = out.strip().splitlines()[-1][:140] if out.strip() else ""
        print(f"  [V1 retry {attempt+1}/{retries}] rc={rc} ({tail_msg}), sleeping {wait}s...", flush=True)
        time.sleep(wait)
    return rc, out


def _colab_exec_py(cfg_path: Path, session: str, py_code: str, timeout: int = 90) -> Tuple[int, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="v1_colab_", delete=False, encoding="utf-8") as tf:
        tf.write(py_code)
        tmp_path = tf.name
    try:
        return _colab_retry(
            _colab_cmd(cfg_path, "exec", "-s", session, "--timeout", str(max(20, timeout - 15)), "-f", tmp_path),
            timeout=timeout,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _provision_gpu_patient(
    cfg_path: Path,
    session: str,
    a100_rounds: int = 1,
    round_sleep: int = 20,
    allow_fallback: bool = True,
) -> str:
    rc, out = _run_cmd(_colab_cmd(cfg_path, "status", "-s", session), timeout=35)
    if rc == 0 and ("Status:" in out or "IDLE" in out or "BUSY" in out or "READY" in out or "endpoint" in out.lower()) and "NOT_FOUND" not in out:
        print(f"[V1 SESSION] Reusing existing session: {session}", flush=True)
        return "reused"

    a100_cands = (
        ("A100", ("--gpu", "A100")),
    )
    for rnd in range(1, max(1, a100_rounds) + 1):
        for label, gpu_args in a100_cands:
            print(f"[V1 PROVISION rnd={rnd}/{a100_rounds}] Trying {label}: colab new -s {session} {' '.join(gpu_args)}", flush=True)
            rc, out = _run_cmd(_colab_cmd(cfg_path, "new", "-s", session, *gpu_args), timeout=70)
            if rc == 0:
                print(f"[V1 PROVISION OK] {session} allocated on {label}!", flush=True)
                return label
            last_ln = out.strip().splitlines()[-1] if out.strip() else ""
            print(f"  [V1 MISS] {label} rc={rc}: {last_ln}", flush=True)
            _run_cmd(_colab_cmd(cfg_path, "stop", "-s", session), timeout=30)
            time.sleep(3)
        if rnd < a100_rounds:
            print(f"  [V1 WAIT] Waiting {round_sleep}s before next A100 attempt...", flush=True)
            time.sleep(round_sleep)

    if not allow_fallback:
        raise RuntimeError(f"A100 unavailable after {a100_rounds} rounds (--a100-only set)!")

    for label, gpu_args in (
        ("L4", ("--gpu", "L4")),
        ("T4-HighMem", ("--gpu", "T4", "--high-mem")),
        ("T4", ("--gpu", "T4")),
    ):
        print(f"[V1 FALLBACK] Trying {label}: colab new -s {session} {' '.join(gpu_args)}", flush=True)
        rc, out = _run_cmd(_colab_cmd(cfg_path, "new", "-s", session, *gpu_args), timeout=70)
        if rc == 0:
            print(f"[V1 PROVISION OK] {session} allocated on {label}!", flush=True)
            return label
        last_ln = out.strip().splitlines()[-1] if out.strip() else ""
        print(f"  [V1 MISS] {label} rc={rc}: {last_ln}", flush=True)
        _run_cmd(_colab_cmd(cfg_path, "stop", "-s", session), timeout=30)
        time.sleep(3)
    raise RuntimeError("V5 failed to allocate ANY Colab GPU!")


def _emit_job_block(jb: V1Job, r: str) -> List[str]:
    blk = [
        f"  if [ ! -f {r}/logs/{jb.name}.done ]; then",
        f"    echo '=== [LANE {jb.lane}] JOB START: {jb.name} ===' >> {r}/logs/master.log",
    ]
    if jb.pre_hook:
        blk.append(f"    {jb.pre_hook}")
    blk.extend([
        f"    ( {jb.cmd} ) > {r}/logs/{jb.name}.log 2>&1",
        "    RC=$?",
        "    if [ $RC -eq 0 ]; then",
        f"      tar -czf {r}/{jb.name}.tar.gz -C {r}/out/{jb.name} .",
        f"      echo 'OK' > {r}/logs/{jb.name}.done",
        f"      echo '=== [LANE {jb.lane}] JOB OK: {jb.name} ===' >> {r}/logs/master.log",
        "    else",
        f'      echo "FAIL:$RC" > {r}/logs/{jb.name}.fail',
        f'      echo "=== [LANE {jb.lane}] JOB FAIL: {jb.name} rc=$RC ===" >> {r}/logs/master.log',
        "    fi",
        "  fi",
    ])
    return blk


def _build_worker_sh(zone: str, jobs: Sequence[V1Job]) -> str:
    r = str(_zone_paths(zone)["remote_root"])
    eda_cli = f"{r}/eda-core/target/release/eda-core-cli"
    lane_a = [j for j in jobs if j.lane == "A"]
    lane_b = [j for j in jobs if j.lane == "B"]
    need_rust = any(j.name.startswith("micro_v1_") for j in lane_b)

    lines = [
        "#!/usr/bin/env bash",
        "set +e",
        f"ROOT={r}",
        f"mkdir -p {r}/logs {r}/out {r}/clean_dagger6",
        f"cd {r} || exit 1",
        'export PATH="/root/.cargo/bin:${PATH}"',
        "export PYTHONUNBUFFERED=1",
        "unset CUDA_VISIBLE_DEVICES || true",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        f"echo '[V1 {zone.upper()} START]' $(date -u) > {r}/logs/master.log",
        f"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> {r}/logs/master.log 2>&1 || true",
        'VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc "0-9")',
        'VRAM_MB=${VRAM_MB:-0}',
        'if [ "$VRAM_MB" -ge 22000 ]; then PARALLEL_MODE=2; else PARALLEL_MODE=1; fi',
        f'echo "[V1 HW] VRAM_MB=$VRAM_MB -> PARALLEL_MODE=$PARALLEL_MODE" >> {r}/logs/master.log',
        f'python3 -c "import torch; assert torch.cuda.is_available(), \'NO CUDA\'; print(\'CUDA_OK:\', torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory//(1024**2), \'MB\')" >> {r}/logs/setup.log 2>&1',
        "if [ $? -ne 0 ]; then echo 'FATAL_NO_CUDA' > " + f"{r}/logs/ALL.done; exit 99; fi",
        "",
        "run_lane_a() {",
    ]
    if lane_a:
        for jb in lane_a:
            lines.extend(_emit_job_block(jb, r))
    else:
        lines.append("  true")
    lines += [
        "}",
        "",
        "run_lane_b() {",
    ]
    if need_rust:
        lines += [
            f"  if [ ! -x {eda_cli} ]; then",
            f"    echo '[LANE B] Building native Linux eda-core-cli...' >> {r}/logs/master.log",
            '    if ! command -v cargo >/dev/null 2>&1; then',
            f'      curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable >> {r}/logs/setup.log 2>&1',
            '      export PATH="/root/.cargo/bin:${PATH}"',
            "    fi",
            f"    (cd {r}/eda-core && cargo build --release --bin eda-core-cli) >> {r}/logs/setup.log 2>&1",
            f'    echo "[LANE B] cargo build rc=$?" >> {r}/logs/master.log',
            "  fi",
        ]
    if lane_b:
        for jb in lane_b:
            lines.extend(_emit_job_block(jb, r))
    else:
        lines.append("  true")
    lines += [
        "}",
        "",
        'if [ "$PARALLEL_MODE" -eq 2 ]; then',
        f"  echo '[V1 {zone.upper()} EXEC] Launching Lane A (Sense/Draft/DJ/Macro) + Lane B (Micro SFT->RL->Judge) IN PARALLEL!' >> {r}/logs/master.log",
        "  run_lane_a &",
        "  PID_A=$!",
        "  sleep 5",
        "  run_lane_b &",
        "  PID_B=$!",
        "  wait $PID_A",
        "  wait $PID_B",
        "else",
        f"  echo '[V1 {zone.upper()} EXEC] VRAM < 22GB -> Running Lane A then Lane B sequentially (OOM-safe)!' >> {r}/logs/master.log",
        "  run_lane_a",
        "  run_lane_b",
        "fi",
        f"echo 'ALL_DONE' > {r}/logs/ALL.done",
    ]
    return "\n".join(lines) + "\n"


def _is_done_local(out_root: Path, jb: V1Job) -> bool:
    jdir = out_root / jb.name
    op = jdir / jb.expected_onnx
    return (jdir / "metrics.json").is_file() and op.is_file() and op.stat().st_size > 1024


def _download_job_and_log(
    cfg_path: Path,
    session: str,
    remote_root: str,
    out_root: Path,
    logs_root: Path,
    jb: V1Job,
) -> None:
    jdir = out_root / jb.name
    jdir.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    local_tar = jdir / f"{jb.name}.tar.gz"
    rc, out = _colab_retry(
        _colab_cmd(cfg_path, "download", "-s", session, f"{remote_root}/{jb.name}.tar.gz", str(local_tar)),
        timeout=300,
    )
    if rc != 0:
        raise RuntimeError(f"V5 failed downloading {jb.name}.tar.gz: {out}")
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(jdir)
    try:
        local_tar.unlink()
    except OSError:
        pass
    _colab_retry(
        _colab_cmd(cfg_path, "download", "-s", session, f"{remote_root}/logs/{jb.name}.log", str(logs_root / f"{jb.name}.log")),
        timeout=90,
    )
    print(f"[V1 DOWNLOADED OK] [{jb.lane}] {jb.name} -> {jdir}", flush=True)


def run_zone(zone: str, args: argparse.Namespace) -> int:
    zp = _zone_paths(zone)
    remote_root = str(zp["remote_root"])
    out_root = Path(zp["out_root"])
    logs_root = Path(zp["logs_root"])
    bundles_root = Path(zp["bundles_root"])
    session = args.session if (args.session and args.zone != "both") else str(zp["session_default"])

    jobs = build_v1_jobs(zone=zone, rust_workers=args.rust_workers, max_rl_wall=args.max_rl_wall)
    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        jobs = [j for j in jobs if j.name in want]
    pending = [j for j in jobs if not _is_done_local(out_root, j)]
    la = [j.name for j in pending if j.lane == "A"]
    lb = [j.name for j in pending if j.lane == "B"]
    print(
        f"\n[V1 {zone.upper()} PLAN] session={session} total={len(jobs)} pending={len(pending)} | "
        f"Lane A={la} | Lane B={lb} | out={out_root}",
        flush=True,
    )
    if args.plan_only:
        for jb in pending:
            print(f"  [{jb.lane}] {jb.name:26s} -> {jb.expected_onnx}", flush=True)
        return 0
    if not pending:
        print(f"[V1 {zone.upper()}] All {len(jobs)} from-scratch jobs already completed locally!", flush=True)
        return 0

    tars = {} if args.attach_only else pack_v1_zone_bundles(zone, [j.name for j in pending])
    if args.pack_only:
        print(f"[V1 {zone.upper()} PACK-ONLY OK] {len(tars)} bundles verified in {bundles_root}", flush=True)
        return 0

    bundles_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)
    cfg_path = bundles_root / f"colab_v1_{zone}_cfg.json"
    sh_name = f"run_v1_{zone}.sh"

    failed_count = 0
    try:
        if args.attach_only:
            print(f"[V1 {zone.upper()} ATTACH] Re-attaching directly to running Colab session {session}!", flush=True)
        else:
            gpu_label = _provision_gpu_patient(
                cfg_path,
                session,
                a100_rounds=args.a100_rounds,
                round_sleep=args.round_sleep,
                allow_fallback=(not args.a100_only),
            )
            print(f"[V1 {zone.upper()} DEPS] ({gpu_label}) Installing onnx/onnxruntime/onnxscript/scipy/scikit-learn...", flush=True)
            rc, out = _colab_retry(
                _colab_cmd(cfg_path, "install", "-s", session, "onnx", "onnxruntime", "onnxscript", "scipy", "scikit-learn"),
                timeout=240,
            )
            if rc != 0:
                raise RuntimeError(f"V5 colab install failed: {out[-400:]}")

            for _, tp in tars.items():
                print(f"[V1 {zone.upper()} UPLOAD] {tp.name} ({tp.stat().st_size/(1024*1024):.1f} MB)...", flush=True)
                rc, out = _colab_retry(_colab_cmd(cfg_path, "upload", "-s", session, str(tp), f"/content/{tp.name}"), timeout=600)
                if rc != 0:
                    raise RuntimeError(f"V5 upload {tp.name} failed: {out[-400:]}")

            worker_sh = _build_worker_sh(zone, pending)
            tar_names = [tp.name for tp in tars.values()]
            setup_py = f"""
import os, subprocess, tarfile
from pathlib import Path
root = Path({remote_root!r})
root.mkdir(parents=True, exist_ok=True)
subprocess.run(['pkill', '-f', {sh_name!r}], check=False)
logs_d = root / 'logs'
if logs_d.is_dir():
    for fp in list(logs_d.glob('*.fail')) + [logs_d / 'ALL.done']:
        if fp.exists():
            fp.unlink()
for tn in {tar_names!r}:
    with tarfile.open('/content/' + tn, 'r:gz') as tf:
        tf.extractall(root)
sh = root / {sh_name!r}
sh.write_text({worker_sh!r}, encoding='utf-8')
os.chmod(sh, 0o755)
subprocess.Popen(['bash', str(sh)], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('V1_WORKER_LAUNCHED_OK')
"""
            rc, out = _colab_exec_py(cfg_path, session, setup_py, timeout=300)
            if rc != 0 or "V1_WORKER_LAUNCHED_OK" not in out:
                raise RuntimeError(f"V5 launch failed: rc={rc} out={out[-500:]}")
            print(f"[V1 {zone.upper()} LAUNCHED] Full 9-job From-Scratch worker running on Colab ({gpu_label})!", flush=True)

        t0 = time.perf_counter()
        downloaded = set()
        failed_logged = set()
        seen_lines: Dict[str, int] = {}
        while time.perf_counter() - t0 < args.max_watch_sec:
            time.sleep(30)
            poll_py = f"""
import json
from pathlib import Path
root = Path({remote_root!r}) / 'logs'
res = {{'all_done': (root / 'ALL.done').exists(), 'master_tail': (root / 'master.log').read_text(errors='replace').splitlines()[-6:] if (root / 'master.log').exists() else [], 'jobs': {{}}}}
for name in {[j.name for j in pending]!r}:
    lp = root / f'{{name}}.log'
    lines = lp.read_text(encoding='utf-8', errors='replace').splitlines() if lp.exists() else []
    res['jobs'][name] = {{
        'done': (root / f'{{name}}.done').exists(),
        'fail': (root / f'{{name}}.fail').read_text().strip() if (root / f'{{name}}.fail').exists() else '',
        'n_lines': len(lines),
        'tail': lines[-4:],
    }}
print('POLL_JSON:' + json.dumps(res))
"""
            rc, out = _colab_exec_py(cfg_path, session, poll_py, timeout=75)
            if rc != 0 or "POLL_JSON:" not in out:
                print(f"  [V1:{zone} poll miss rc={rc}] continuing...", flush=True)
                continue
            payload = json.loads(out.split("POLL_JSON:", 1)[1].splitlines()[0])
            for jb in pending:
                st = payload["jobs"][jb.name]
                if st["n_lines"] > seen_lines.get(jb.name, 0):
                    seen_lines[jb.name] = st["n_lines"]
                    for ln in st["tail"][-2:]:
                        print(f"  [V1:{zone}:{jb.lane}:{jb.name}] {ln}", flush=True)
                if st["fail"] and jb.name not in failed_logged:
                    failed_logged.add(jb.name)
                    print(f"  [V1:{zone} FAIL] [{jb.lane}] {jb.name}: {st['fail']} | tail={st['tail']}", flush=True)
                    _colab_retry(
                        _colab_cmd(cfg_path, "download", "-s", session, f"{remote_root}/logs/{jb.name}.log", str(logs_root / f"{jb.name}.fail.log")),
                        timeout=90,
                    )
                if st["done"] and jb.name not in downloaded:
                    try:
                        _download_job_and_log(cfg_path, session, remote_root, out_root, logs_root, jb)
                        downloaded.add(jb.name)
                    except Exception as dl_exc:
                        print(f"  [V1:{zone} DOWNLOAD RETRY NEXT TICK] [{jb.lane}] {jb.name}: {dl_exc}", flush=True)
            if payload["all_done"] or (len(downloaded) + len(failed_logged)) >= len(pending):
                failed_count = len(failed_logged)
                print(
                    f"[V1 {zone.upper()} FINISHED] ok={len(downloaded)}/{len(pending)} fail={failed_count} "
                    f"in {(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )
                break
    finally:
        print(f"[V1 {zone.upper()} CLEANUP] Stopping ONLY session {session}...", flush=True)
        _run_cmd(_colab_cmd(cfg_path, "stop", "-s", session), timeout=60)
        _, out_u = _run_cmd(_colab_cmd(cfg_path, "usage"), timeout=45)
        print(f"[V1 {zone.upper()} USAGE]\n{out_u.strip()}", flush=True)
    return 0 if failed_count == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="OXME v1.0.0 Dual-License From-Scratch Colab Orchestrator.")
    ap.add_argument("--zone", choices=["apache2", "gpl3", "both"], default="both")
    ap.add_argument("--session", type=str, default="")
    ap.add_argument("--a100-rounds", type=int, default=1)
    ap.add_argument("--round-sleep", type=int, default=20)
    ap.add_argument("--a100-only", action="store_true")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--attach-only", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--rust-workers", type=int, default=8)
    ap.add_argument("--max-rl-wall", type=int, default=3000)
    ap.add_argument("--max-watch-sec", type=int, default=36000)
    args = ap.parse_args()

    zones = ("apache2", "gpl3") if args.zone == "both" else (args.zone,)
    rc_all = 0
    for z in zones:
        rc = run_zone(z, args)
        if rc != 0:
            rc_all = rc
    return rc_all


if __name__ == "__main__":
    raise SystemExit(main())


