"""Atomic status heartbeat writer for pcb-sch-lab pipeline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

LAB_ROOT = Path(__file__).resolve().parent.parent
STATUS_PATH = LAB_ROOT / "artifacts" / "status.json"


def update_status(
    stage: str,
    sheets_parsed: Optional[int] = None,
    sheets_aesthetic_kept: Optional[int] = None,
    sch_layout_val_metrics: Optional[Dict[str, Any]] = None,
    sch_critic_val_metrics: Optional[Dict[str, Any]] = None,
    compiler_bench_metrics: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically update artifacts/status.json preserving prior fields when omitted."""
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cur: Dict[str, Any] = {}
    if STATUS_PATH.exists():
        try:
            cur = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            cur = {}

    cur["stage"] = stage
    if sheets_parsed is not None:
        cur["sheets_parsed"] = int(sheets_parsed)
    elif "sheets_parsed" not in cur:
        cur["sheets_parsed"] = 0

    if sheets_aesthetic_kept is not None:
        cur["sheets_aesthetic_kept"] = int(sheets_aesthetic_kept)
    elif "sheets_aesthetic_kept" not in cur:
        cur["sheets_aesthetic_kept"] = 0

    if sch_layout_val_metrics is not None:
        cur["sch_layout_val_metrics"] = sch_layout_val_metrics
    elif "sch_layout_val_metrics" not in cur:
        cur["sch_layout_val_metrics"] = {}

    if sch_critic_val_metrics is not None:
        cur["sch_critic_val_metrics"] = sch_critic_val_metrics
    elif "sch_critic_val_metrics" not in cur:
        cur["sch_critic_val_metrics"] = {}

    if compiler_bench_metrics is not None:
        cur["compiler_bench_metrics"] = compiler_bench_metrics
    elif "compiler_bench_metrics" not in cur:
        cur["compiler_bench_metrics"] = {}

    if extra:
        for k, v in extra.items():
            cur[k] = v

    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATUS_PATH)
    return cur
