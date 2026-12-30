"""Atomic status heartbeat writer for v2 long-horizon pipeline monitoring."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

LAB_ROOT = Path(__file__).resolve().parent.parent
STATUS_PATH = LAB_ROOT / "artifacts" / "v2" / "status_v2.json"


def update_status_v2(
    stage: str,
    boards_collected: Optional[int] = None,
    sch_matched: Optional[int] = None,
    current_exp: Optional[str] = None,
    metrics_snapshot: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically update artifacts/v2/status_v2.json preserving prior fields when omitted."""
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cur: Dict[str, Any] = {}
    if STATUS_PATH.exists():
        try:
            cur = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            cur = {}

    cur["stage"] = stage
    if boards_collected is not None:
        cur["boards_collected"] = int(boards_collected)
    elif "boards_collected" not in cur:
        cur["boards_collected"] = 0

    if sch_matched is not None:
        cur["sch_matched"] = int(sch_matched)
    elif "sch_matched" not in cur:
        cur["sch_matched"] = 0

    if current_exp is not None:
        cur["current_exp"] = current_exp
    elif "current_exp" not in cur:
        cur["current_exp"] = ""

    if metrics_snapshot is not None:
        cur["metrics_snapshot"] = metrics_snapshot
    elif "metrics_snapshot" not in cur:
        cur["metrics_snapshot"] = {}

    if extra:
        for k, v in extra.items():
            cur[k] = v

    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATUS_PATH)
    return cur
