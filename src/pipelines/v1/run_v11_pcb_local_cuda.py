# -*- coding: utf-8 -*-
r"""Local CUDA (RTX 5060 Ti + Multi-Core Native Rust) Full From-Scratch PCB Suite Runner for OXME v1.1.0-apache2.

Runs all 6 pure-permissive (`Apache-2.0`) PCB jobs sequentially on local GPU + 14 CPU Rust workers
using the expanded v1.1.0 `permissive_pcb/` (base + +1,165 newly harvested pure-permissive 3-CAD boards):
  1. `macro_v1_scratch`        (BoardFlow-HG Macro Placer, b1=60, b2=20, jlc_upsample=2)
  2. `micro_v1_base_scratch`   (Micro v4.0 Flow-SFT, 90 epochs, jlc_upsample=2)
  3. `micro_v1_guard_scratch`  (Micro v4.2 GRPO-Guard RL + real Rust eda-core-cli.exe, 120 steps, DAgger-R6 harvest)
  4. `micro_v1_nft_scratch`    (Micro v4.2 DiffusionNFT RL + real Rust eda-core-cli.exe, 120 steps, DAgger-R6 harvest)
  5. `mj_v1_bal_scratch`       (VeriHGN v3.2 Micro-Judge Balanced + 3-branch WARM on fresh clean-room R6)
  6. `mj_v1_cu_scratch`        (VeriHGN v3.2 Micro-Judge Copper + 3-branch WARM on fresh clean-room R6)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OXME_ROOT = HERE.parents[2]
if str(OXME_ROOT) not in sys.path:
    sys.path.insert(0, str(OXME_ROOT))
import paths as P  # noqa: E402


def _run_step(name: str, cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [LOCAL RTX 5060 Ti v1.1.0] START: {name} ===", flush=True)
    print("  CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["OXME_ALLOW_LOCAL_CUDA"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    with log_path.open("w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(OXME_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            sys.stdout.write(f"  [{name}] {line}")
            sys.stdout.flush()
        rc = proc.wait()
    dt = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"[LOCAL FAIL] {name} exited rc={rc} after {dt:.1f}s (log: {log_path})")
    print(f"=== [LOCAL RTX 5060 Ti v1.1.0] OK: {name} ({dt/60:.1f}m) ===", flush=True)


def _archive_v100_pcb_jobs(out_root: Path) -> None:
    arc = P.MODELS_DIR / "v1_runs" / "apache2_v100_archive"
    arc.mkdir(parents=True, exist_ok=True)
    for d in (
        "macro_v1_scratch",
        "micro_v1_base_scratch",
        "micro_v1_guard_scratch",
        "micro_v1_nft_scratch",
        "mj_v1_bal_scratch",
        "mj_v1_cu_scratch",
        "clean_dagger6",
    ):
        src = out_root / d
        dst = arc / d
        if src.is_dir() and not dst.is_dir():
            shutil.move(str(src), str(dst))
            print(f"[ARCHIVE v1.0.0] {d} -> {dst}", flush=True)
        elif src.is_dir():
            shutil.rmtree(src)
            print(f"[CLEARED] old {d} (already archived)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Local RTX 5060 Ti full PCB runner for OXME v1.1.0-apache2.")
    ap.add_argument("--rust-workers", type=int, default=14)
    ap.add_argument("--outer-steps", type=int, default=120)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-rl-wall", type=int, default=3600)
    ap.add_argument("--resume", action="store_true", help="Resume without archiving already-completed v1.1.0 PCB jobs")
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment!")
    print(f"[CUDA OK] {torch.cuda.get_device_name(0)} | torch={torch.__version__} | rust_workers={args.rust_workers}", flush=True)

    eda_cli = P.APP_EDA_CLI_EXE
    if not eda_cli.is_file():
        raise FileNotFoundError(f"Missing local Rust eda-core-cli.exe at {eda_cli}")

    out_root = P.V1_APACHE2_OUT_DIR
    logs_root = P.V1_APACHE2_LOGS_DIR
    pcb_root = P.V4_EXPORTS_DIR / "permissive_pcb"
    py_exe = sys.executable

    if not args.resume:
        _archive_v100_pcb_jobs(out_root)

    macro_py = P.PIPELINES_DIR / "macro" / "train_macro_v25.py"
    sft_py = P.PIPELINES_DIR / "micro" / "train_micro_v40_mix_dflow.py"
    rl_py = P.V4_PIPELINES_DIR / "micro" / "train_micro_v42.py"
    mj_py = P.V4_PIPELINES_DIR / "micro_judge" / "train_micro_judge_v4.py"

    # 1. Macro Placer (From-Scratch on expanded v1.1.0 permissive_pcb/macro)
    macro_dir = out_root / "macro_v1_scratch"
    if not ((macro_dir / "boardflow_hg_v21_sch_compact.onnx").is_file() and (macro_dir / "metrics.json").is_file()):
        macro_dir.mkdir(parents=True, exist_ok=True)
        _run_step(
            "macro_v1_scratch",
            [
                py_exe, "-u", str(macro_py),
                "--track", "scratch",
                "--data-dir", str(pcb_root / "macro"),
                "--macro-lab-dir", str(P.CORE_MACRO_DIR),
                "--b1-epochs", "60",
                "--b2-epochs", "20",
                "--jlc-upsample", "2",
                "--device", "cuda",
                "--out-dir", str(macro_dir),
            ],
            logs_root / "macro_v1_scratch.local.log",
        )
    else:
        print("[SKIP] macro_v1_scratch already complete.", flush=True)

    # 2. Micro Base SFT (From-Scratch on expanded v1.1.0 permissive_pcb/micro)
    sft_dir = out_root / "micro_v1_base_scratch"
    sft_ckpt = sft_dir / "micro_v40_base_scratch.pt"
    if not (sft_ckpt.is_file() and (sft_dir / "micro_v40_base_scratch.onnx").is_file()):
        sft_dir.mkdir(parents=True, exist_ok=True)
        _run_step(
            "micro_v1_base_scratch",
            [
                py_exe, "-u", str(sft_py),
                "--stage", "sft_scratch",
                "--track", "scratch",
                "--data-dir", str(pcb_root / "micro"),
                "--ad-micro-pkl", str(pcb_root / "micro" / "ad_micro_train_v22_5gate.pkl"),
                "--jlc-train-pkl", str(pcb_root / "micro" / "jlc_micro_train_v2.pkl"),
                "--jlc-val-pkl", str(pcb_root / "micro" / "jlc_micro_val_v2.pkl"),
                "--codex-audit", str(pcb_root / "micro" / "_no_audit.json"),
                "--blind200-pkl", str(pcb_root / "micro" / "_no_blind200.pkl"),
                "--grpo-dir", str(pcb_root / "micro" / "grpo"),
                "--eda-cli", str(eda_cli),
                "--rust-workers", str(args.rust_workers),
                "--sft-epochs", "90",
                "--jlc-upsample", "2",
                "--device", "cuda",
                "--out-dir", str(sft_dir),
            ],
            logs_root / "micro_v1_base_scratch.local.log",
        )
    else:
        print("[SKIP] micro_v1_base_scratch already complete.", flush=True)

    # 3 & 4. Micro RL (GRPO-Guard & DiffusionNFT with real Rust + clean DAgger-R6 harvest)
    for mode, name, extra in [
        ("grpo_guard", "micro_v1_guard_scratch", []),
        ("diffusion_nft", "micro_v1_nft_scratch", ["--eta-max", "0.85"]),
    ]:
        jdir = out_root / name
        tr = jdir / f"dagger_r6_{name}_train.pkl"
        if (jdir / "metrics.json").is_file() and (jdir / f"{name}.onnx").is_file() and tr.is_file() and tr.stat().st_size > 1024:
            print(f"[SKIP] {name} already complete with DAgger-R6 harvest.", flush=True)
            continue
        if jdir.is_dir():
            shutil.rmtree(jdir)
        jdir.mkdir(parents=True, exist_ok=True)
        _run_step(
            name,
            [
                py_exe, "-u", str(rl_py),
                "--init-ckpt", str(sft_ckpt),
                "--data-dir", str(pcb_root / "micro"),
                "--grpo-dir", str(pcb_root / "micro" / "grpo"),
                "--dagger2-pkl", "",
                "--dagger3-pkl", "",
                "--eda-cli", str(eda_cli),
                "--rust-workers", str(args.rust_workers),
                "--outer-steps", str(args.outer_steps),
                "--eval-every", str(args.eval_every),
                "--conds-per-step", "4",
                "--group-size", "8",
                "--k-steps", "10",
                "--unmask-steps", "7",
                "--alpha-wl", "0.55",
                "--jlc-upsample", "2",
                "--max-wall-sec", str(args.max_rl_wall),
                "--harvest-dagger6",
                "--device", "cuda",
                "--rl-mode", mode,
                *extra,
                "--out-dir", str(jdir),
                "--out-prefix", name,
            ],
            logs_root / f"{name}.local.log",
        )

    # Sync fresh clean-room R6 into clean_dagger6/
    r6_dir = out_root / "clean_dagger6"
    if r6_dir.is_dir():
        shutil.rmtree(r6_dir)
    r6_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for rl_name in ("micro_v1_guard_scratch", "micro_v1_nft_scratch"):
        for fp in sorted((out_root / rl_name).glob("dagger_r6_*.pkl")):
            shutil.copy2(fp, r6_dir / fp.name)
            copied.append((fp.name, fp.stat().st_size))
    print(f"[CLEAN DAGGER-R6 SYNCED] {copied}", flush=True)

    # 5 & 6. Micro-Judge (Balanced & Copper)
    for obj, name in [("balanced", "mj_v1_bal_scratch"), ("copper", "mj_v1_cu_scratch")]:
        jdir = out_root / name
        if (jdir / "metrics.json").is_file() and (jdir / f"{name}.onnx").is_file():
            print(f"[SKIP] {name} already complete.", flush=True)
            continue
        jdir.mkdir(parents=True, exist_ok=True)
        _run_step(
            name,
            [
                py_exe, "-u", str(mj_py),
                "--layout-lab-dir", str(P.CORE_MICRO_DIR),
                "--data-dir", str(pcb_root / "micro"),
                "--dagger-hist-dir", str(pcb_root / "dagger_hist"),
                "--dagger5-dir", str(pcb_root / "dagger5"),
                "--dagger6-dir", str(r6_dir),
                "--track", "scratch",
                "--use-normuon",
                "--num-layers", "3",
                "--epochs", "20",
                "--steps-per-epoch", "110",
                "--boards-per-batch", "8",
                "--k-group", "8",
                "--defect-pos-weight", "6.0",
                "--warm-branches", "3",
                "--warm-epochs", "6",
                "--jlc-upsample", "2",
                "--device", "cuda",
                "--objective", obj,
                "--out-dir", str(jdir),
                "--out-prefix", name,
            ],
            logs_root / f"{name}.local.log",
        )

    print("\n=== ALL 6 LOCAL v1.1.0-apache2 PCB JOBS COMPLETE! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
