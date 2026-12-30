# -*- coding: utf-8 -*-
r"""Local CUDA (RTX 5060 Ti + Multi-Core Native Rust) Runner for OXME v1.0.0-apache2 Micro + Micro-Judge.

Runs strictly clean-room pure-permissive (`Apache-2.0`) Micro RL (GRPO-Guard + DiffusionNFT)
harvesting fresh clean-room DAgger-R6 rollouts, followed by VeriHGN v3.2 Micro-Judge (Balanced + Copper):
  1. `micro_v1_guard_scratch` (real-Rust `eda-core-cli.exe`, 14 CPU workers + CUDA GPU, 120 outer steps)
  2. `micro_v1_nft_scratch`   (real-Rust `eda-core-cli.exe`, 14 CPU workers + CUDA GPU, 120 outer steps)
  3. `mj_v1_bal_scratch`      (VeriHGN v3.2 Balanced + 3-branch WARM on clean-room R6 + 3-CAD)
  4. `mj_v1_cu_scratch`       (VeriHGN v3.2 Copper + 3-branch WARM on clean-room R6 + 3-CAD)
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
    print(f"\n=== [LOCAL RTX 5060 Ti] START: {name} ===", flush=True)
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
    print(f"=== [LOCAL RTX 5060 Ti] OK: {name} ({dt/60:.1f}m) ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Local CUDA runner for v1.0.0-apache2 Micro RL + Micro-Judge.")
    ap.add_argument("--rust-workers", type=int, default=14)
    ap.add_argument("--outer-steps", type=int, default=120)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-rl-wall", type=int, default=3600)
    ap.add_argument("--force-rl", action="store_true", help="Re-run Guard & NFT RL even if old step-0 T4 outputs exist")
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
    sft_ckpt = out_root / "micro_v1_base_scratch" / "micro_v40_base_scratch.pt"
    if not sft_ckpt.is_file():
        raise FileNotFoundError(f"Missing base SFT checkpoint: {sft_ckpt}")

    rl_py = P.V4_PIPELINES_DIR / "micro" / "train_micro_v42.py"
    mj_py = P.V4_PIPELINES_DIR / "micro_judge" / "train_micro_judge_v4.py"
    py_exe = sys.executable

    def _has_real_r6(d: Path, prefix: str) -> bool:
        tr = d / f"dagger_r6_{prefix}_train.pkl"
        return (d / "metrics.json").is_file() and (d / f"{prefix}.onnx").is_file() and tr.is_file() and tr.stat().st_size > 1024

    for mode, name, extra in [
        ("grpo_guard", "micro_v1_guard_scratch", []),
        ("diffusion_nft", "micro_v1_nft_scratch", ["--eta-max", "0.85"]),
    ]:
        jdir = out_root / name
        if not args.force_rl and _has_real_r6(jdir, name):
            print(f"[SKIP] {name} already has real DAgger-R6 train harvest!", flush=True)
            continue
        if jdir.is_dir():
            shutil.rmtree(jdir)
        jdir.mkdir(parents=True, exist_ok=True)
        cmd = [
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
        ]
        _run_step(name, cmd, logs_root / f"{name}.local.log")

    # Sync clean-room R6 into clean_dagger6/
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

    for obj, name in [("balanced", "mj_v1_bal_scratch"), ("copper", "mj_v1_cu_scratch")]:
        jdir = out_root / name
        if (jdir / "metrics.json").is_file() and (jdir / f"{name}.onnx").is_file():
            print(f"[SKIP] {name} already done!", flush=True)
            continue
        jdir.mkdir(parents=True, exist_ok=True)
        cmd = [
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
        ]
        _run_step(name, cmd, logs_root / f"{name}.local.log")

    print("\n=== ALL LOCAL v1.0.0-apache2 MICRO + MICRO-JUDGE JOBS COMPLETE! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
