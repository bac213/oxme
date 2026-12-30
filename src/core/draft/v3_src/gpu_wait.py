"""GPU Courtesy Gate: never allocate CUDA VRAM if another training job holds the GPU."""

from __future__ import annotations

import os
import subprocess
import time
from typing import List, Tuple

FORBIDDEN_PROCS = ("train_and_export_v2", "train_critic", "train_flow", "train_sch_layout", "train_sch_critic")


def check_gpu_free(max_used_mib: int = 3000) -> Tuple[bool, int, List[str]]:
    """Return (is_free, vram_used_mib, blocking_processes)."""
    vram_used = 99999
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8").strip()
        vram_used = int(out.splitlines()[0].strip())
    except Exception:
        return False, vram_used, ["nvidia-smi_failed"]

    my_pids = {os.getpid(), os.getppid()}
    blocking: List[str] = []
    try:
        ps_out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"name = 'python.exe'\" | ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }",
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="replace")
        for line in ps_out.splitlines():
            if "|" not in line:
                continue
            pid_s, cmd = line.split("|", 1)
            try:
                pid = int(pid_s.strip())
            except ValueError:
                continue
            if pid in my_pids:
                continue
            low = cmd.lower()
            for kw in FORBIDDEN_PROCS:
                if kw in low:
                    blocking.append(f"pid={pid} ({kw})")
    except Exception:
        pass

    return (vram_used < max_used_mib and len(blocking) == 0), vram_used, blocking


def wait_for_gpu(max_used_mib: int = 3000, poll_sec: int = 30, max_wait_sec: int = 28800) -> None:
    """Wait politely until RTX 5060 Ti 16 GB has < 3000 MiB used and no competing training procs."""
    waited = 0
    while True:
        ok, used_mib, blockers = check_gpu_free(max_used_mib=max_used_mib)
        if ok:
            print(f"[GPU OK] VRAM used={used_mib} MiB (< {max_used_mib} MiB), 0 competing trainers.")
            return
        print(f"[GPU BUSY] VRAM={used_mib} MiB, blockers={blockers}. Sleeping {poll_sec}s...")
        if waited >= max_wait_sec:
            raise RuntimeError(f"Timed out waiting for GPU after {waited}s (VRAM={used_mib}, blockers={blockers})")
        time.sleep(poll_sec)
        waited += poll_sec
