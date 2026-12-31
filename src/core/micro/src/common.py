"""Shared utilities, read-only bridge to pcb-gnn-lab, coordinate transforms, and status heartbeat."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Guarantee zero __pycache__ writes into read-only tools/pcb-gnn-lab
sys.dont_write_bytecode = True

LAB_ROOT = Path(__file__).resolve().parent.parent
GNN_LAB_ROOT = (LAB_ROOT.parent / "pcb-gnn-lab") if (LAB_ROOT.parent / "pcb-gnn-lab" / "src").is_dir() else (LAB_ROOT.parent / "sense")
EDA_CORE_CLI = LAB_ROOT.parent.parent / "packages" / "eda-core" / "target" / "release" / "eda-core-cli.exe"

ARTIFACTS_DIR = LAB_ROOT / "artifacts"
CHECKPOINTS_DIR = LAB_ROOT / "checkpoints"
DATA_DIR = LAB_ROOT / "data"
REPORTS_DIR = LAB_ROOT / "reports"

STATUS_PATH = ARTIFACTS_DIR / "status.json"

FAMILIES_7: Tuple[str, ...] = (
    "audio_codec",
    "mcu_xtal_decoupling",
    "dcdc_buck_boost",
    "usb_esd_interface",
    "opamp_adc_frontend",
    "rf_matching_filter",
    "sensor_imu_power_mux",
)

DEFECT_CLASSES: Tuple[str, ...] = (
    "rc_t_stub",
    "decoupling_order_inverted",
    "decoupling_pushed_far",
    "diff_symmetry_broken",
    "pad_polarity_flipped",
    "self_gnd_blocking",
    "clock_exit_blocked",
    "misaligned",
)


def load_gnn_lab_module(submod: str) -> Any:
    """Import a read-only module from tools/pcb-gnn-lab/src under alias `gnn_lab`."""
    pkg_name = "gnn_lab"
    if pkg_name not in sys.modules:
        init_path = GNN_LAB_ROOT / "src" / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(init_path),
            submodule_search_locations=[str(GNN_LAB_ROOT / "src")],
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load read-only package from {init_path}")
        pkg_mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg_mod
        spec.loader.exec_module(pkg_mod)
    full_name = f"{pkg_name}.{submod}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    mod_path = GNN_LAB_ROOT / "src" / f"{submod}.py"
    spec = importlib.util.spec_from_file_location(full_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_json_retry(path: Path, retries: int = 5, delay: float = 0.25) -> Any:
    """Read JSON safely in case another process is atomically replacing it."""
    last_err: Optional[Exception] = None
    for _ in range(retries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(delay)
    raise RuntimeError(f"Failed to read JSON {path}: {last_err}")


def update_status(
    stage: str,
    bench_100_done: Optional[bool] = None,
    dataset_subgraphs: Optional[Dict[str, int]] = None,
    critic_val_auc: Optional[Dict[str, Any]] = None,
    flow_val_metrics: Optional[Dict[str, Any]] = None,
    best_of_k_win_rate: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically update artifacts/status.json for unified monitoring."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cur: Dict[str, Any] = {}
    if STATUS_PATH.exists():
        try:
            cur = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur["stage"] = stage
    if bench_100_done is not None:
        cur["bench_100_done"] = bench_100_done
    if dataset_subgraphs is not None:
        cur["dataset_subgraphs"] = dataset_subgraphs
    if critic_val_auc is not None:
        cur["critic_val_auc"] = critic_val_auc
    if flow_val_metrics is not None:
        cur["flow_val_metrics"] = flow_val_metrics
    if best_of_k_win_rate is not None:
        cur["best_of_k_win_rate"] = best_of_k_win_rate
    if extra:
        cur.update(extra)
    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATUS_PATH)


# ---------------------------------------------------------------------------
# Coordinate Frame Transforms (KiCad Y-down <-> Standard Y-up / IC-Canonical)
# ---------------------------------------------------------------------------

def mm_to_nm(val_mm: float) -> int:
    return int(round(val_mm * 1_000_000.0))


def nm_to_mm(val_nm: int) -> float:
    return float(val_nm) / 1_000_000.0


def kicad_pt_to_up(x_k: float, y_k: float) -> Tuple[float, float]:
    """Convert KiCad Y-down coordinate (mm) to standard Y-up coordinate (mm)."""
    return (float(x_k), -float(y_k))


def global_up_to_ic_local(
    gx: float, gy: float, ic_x_up: float, ic_y_up: float, ic_rot_deg: float
) -> Tuple[float, float]:
    """Transform Y-up global point into anchor IC's unrotated canonical frame."""
    dx = gx - ic_x_up
    dy = gy - ic_y_up
    rad = math.radians(-ic_rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return (dx * c - dy * s, dx * s + dy * c)


def ic_local_to_global_up(
    lx: float, ly: float, ic_x_up: float, ic_y_up: float, ic_rot_deg: float
) -> Tuple[float, float]:
    """Transform IC-canonical point back to Y-up global board coordinate."""
    rad = math.radians(ic_rot_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return (ic_x_up + lx * c - ly * s, ic_y_up + lx * s + ly * c)


def rotated_rect_half_extents(sx: float, sy: float, rot_deg: float) -> Tuple[float, float]:
    """Exact axis-aligned half-extents (hx, hy) of a rectangle (sx, sy) rotated by rot_deg."""
    rad = math.radians(rot_deg)
    c = abs(math.cos(rad))
    s = abs(math.sin(rad))
    return (0.5 * (c * sx + s * sy), 0.5 * (s * sx + c * sy))


def pad_bounds_up_mm(pad: Any, rot_deg: float) -> Tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) in Y-up mm for a KiCad PadInfo."""
    px, py = kicad_pt_to_up(pad.abs_x, pad.abs_y)
    hx, hy = rotated_rect_half_extents(max(0.05, float(pad.size_x)), max(0.05, float(pad.size_y)), rot_deg)
    return (px - hx, py - hy, px + hx, py + hy)


def comp_pad_envelope_up_mm(comp: Any) -> Tuple[float, float, float, float]:
    """Return component pad outer envelope (min_x, min_y, max_x, max_y) in Y-up mm."""
    if not comp.pads:
        cx, cy = kicad_pt_to_up(comp.x, comp.y)
        hx, hy = rotated_rect_half_extents(max(0.2, comp.length_mm), max(0.2, comp.width_mm), comp.rot_deg)
        return (cx - hx, cy - hy, cx + hx, cy + hy)
    xs0, ys0, xs1, ys1 = [], [], [], []
    for p in comp.pads:
        x0, y0, x1, y1 = pad_bounds_up_mm(p, comp.rot_deg)
        xs0.append(x0)
        ys0.append(y0)
        xs1.append(x1)
        ys1.append(y1)
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def comp_center_of_envelope_up(comp: Any) -> Tuple[float, float]:
    x0, y0, x1, y1 = comp_pad_envelope_up_mm(comp)
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def aabb_overlap_mm(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
    gap: float = 0.0,
) -> float:
    """Return positive overlap area (or depth if gap>0) when boxes violate `gap`, else 0.0."""
    ox = min(a[2], b[2]) - max(a[0], b[0]) + gap
    oy = min(a[3], b[3]) - max(a[1], b[1]) + gap
    if ox > 0.0 and oy > 0.0:
        return ox * oy
    return 0.0


def aabb_gap_mm(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    """Signed L-inf edge-to-edge gap between two boxes (<0 means overlapping)."""
    gx = max(a[0] - b[2], b[0] - a[2])
    gy = max(a[1] - b[3], b[1] - a[3])
    return max(gx, gy)


def resolve_v2_onnx_path() -> Optional[Path]:
    """Return latest frozen SubcircuitGPS v2.1 (if present) or v2 ONNX model path."""
    art_v2 = GNN_LAB_ROOT / "artifacts" / "v2"
    for name in ("subcircuit_gps_v2_1.onnx", "subcircuit_gps_v2.onnx"):
        p = art_v2 / name
        if p.exists():
            return p
    return None


def classify_ic_family(
    ic_comp: Any,
    owned_passives: List[Dict[str, Any]],
    domain_tags: Optional[List[str]] = None,
) -> Optional[str]:
    """Classify an IC subcircuit into one of the 7 hardware families using v2 rules."""
    tv2 = load_gnn_lab_module("templates_v2")
    entry = {
        "ic_ref": ic_comp.ref,
        "ic_value": ic_comp.value,
        "ic_footprint": ic_comp.footprint,
        "ic_pin_count": ic_comp.pin_count,
        "domain_tags": domain_tags or [],
        "owned_passives": owned_passives,
    }
    fam, _ = tv2.classify_template_family_v2(entry)
    return fam


def get_ic_pin_outward_normal_canonical(
    lx: float, ly: float, ic_min_x: float, ic_min_y: float, ic_max_x: float, ic_max_y: float
) -> Tuple[float, float]:
    """Compute unit outward normal (nx, ny) for an IC pin in IC-canonical Y-up coordinates."""
    w = max(0.2, ic_max_x - ic_min_x)
    h = max(0.2, ic_max_y - ic_min_y)
    cx = 0.5 * (ic_min_x + ic_max_x)
    cy = 0.5 * (ic_min_y + ic_max_y)
    dx = (lx - cx) / (0.5 * w)
    dy = (ly - cy) / (0.5 * h)
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return (0.0, 1.0)
    if abs(dx) >= abs(dy):
        return (1.0 if dx >= 0.0 else -1.0, 0.0)
    return (0.0, 1.0 if dy >= 0.0 else -1.0)
