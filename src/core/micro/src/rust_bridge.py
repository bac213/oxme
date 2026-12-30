"""Persistent Rust `eda-core-cli.exe --serve` bridge + zero-collision legalizer."""

from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import EDA_CORE_CLI


def _sanitize_field(s: str) -> str:
    return str(s).replace("\r", " ").replace("\n", " ").replace("\t", " ").strip() or "_"


@dataclass
class BoundsNm:
    min_x_nm: int
    min_y_nm: int
    max_x_nm: int
    max_y_nm: int

    def width(self) -> int:
        return self.max_x_nm - self.min_x_nm

    def height(self) -> int:
        return self.max_y_nm - self.min_y_nm

    def center(self) -> Tuple[int, int]:
        return ((self.min_x_nm + self.max_x_nm) // 2, (self.min_y_nm + self.max_y_nm) // 2)

    def clear_of(self, other: "BoundsNm", gap_nm: int = 0) -> bool:
        return (
            self.max_x_nm + gap_nm <= other.min_x_nm
            or other.max_x_nm + gap_nm <= self.min_x_nm
            or self.max_y_nm + gap_nm <= other.min_y_nm
            or other.max_y_nm + gap_nm <= self.min_y_nm
        )

    def contains(self, inner: "BoundsNm") -> bool:
        return (
            self.min_x_nm <= inner.min_x_nm
            and self.min_y_nm <= inner.min_y_nm
            and self.max_x_nm >= inner.max_x_nm
            and self.max_y_nm >= inner.max_y_nm
        )

    def expanded(self, delta_nm: int) -> "BoundsNm":
        return BoundsNm(
            self.min_x_nm - delta_nm,
            self.min_y_nm - delta_nm,
            self.max_x_nm + delta_nm,
            self.max_y_nm + delta_nm,
        )


def move_point_nm(
    px_nm: int, py_nm: int, cx_nm: int, cy_nm: int, dx_nm: int, dy_nm: int, turn_deg: int
) -> Tuple[int, int]:
    """Exact integer-nm CCW rotation around (cx, cy) followed by (dx, dy), matching relaxed.rs."""
    x = px_nm - cx_nm
    y = py_nm - cy_nm
    u = cx_nm + dx_nm
    v = cy_nm + dy_nm
    t = turn_deg % 360
    if t == 90:
        return (u - y, v + x)
    if t == 180:
        return (u - x, v - y)
    if t == 270:
        return (u + y, v - x)
    return (px_nm + dx_nm, py_nm + dy_nm)


def move_bounds_nm(
    b: BoundsNm, cx_nm: int, cy_nm: int, dx_nm: int, dy_nm: int, turn_deg: int
) -> BoundsNm:
    x0, y0 = move_point_nm(b.min_x_nm, b.min_y_nm, cx_nm, cy_nm, dx_nm, dy_nm, turn_deg)
    x1, y1 = move_point_nm(b.max_x_nm, b.max_y_nm, cx_nm, cy_nm, dx_nm, dy_nm, turn_deg)
    return BoundsNm(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


class EdaCoreWorker:
    """Persistent `--serve` process wrapper for eda-core-cli.exe."""

    def __init__(self, bin_path: Path = EDA_CORE_CLI) -> None:
        self.bin_path = Path(bin_path)
        self._proc: Optional[subprocess.Popen[str]] = None
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Missing eda-core-cli.exe at {self.bin_path}")

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [str(self.bin_path), "--serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        return self._proc

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None

    def __enter__(self) -> "EdaCoreWorker":
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def send_frame(self, payload: str, retries: int = 1) -> List[str]:
        if not payload.endswith("\n"):
            payload += "\n"
        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
                lines: List[str] = []
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        rc = proc.poll()
                        raise EOFError(f"eda-core-cli closed stdout unexpectedly (rc={rc})")
                    s = line.rstrip("\r\n")
                    if s == "END":
                        break
                    lines.append(s)
                return lines
            except Exception as exc:
                last_err = exc
                self.close()
                if attempt >= retries:
                    raise
        assert last_err is not None
        raise last_err

    def ping(self) -> bool:
        lines = self.send_frame("PING\n")
        return bool(lines and lines[0] == "PONG")

    def solve_relaxed(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Run `RELAXED ... END` on the Rust worker."""
        lines: List[str] = [
            f"RELAXED {int(req['gap_nm'])} {int(req['comfort_gap_nm'])} "
            f"{int(req['corridor_buffer_nm'])} {int(req['grid_nm'])} "
            f"{int(req['max_reach_nm'])} {int(req.get('iterations', 2400))}",
            f"USABLE {req['usable'].min_x_nm} {req['usable'].min_y_nm} {req['usable'].max_x_nm} {req['usable'].max_y_nm}",
            f"ANCHOR {req['anchor'].min_x_nm} {req['anchor'].min_y_nm} {req['anchor'].max_x_nm} {req['anchor'].max_y_nm}",
        ]
        for obs in req.get("obstacles", []):
            lines.append(f"OBS {obs.min_x_nm} {obs.min_y_nm} {obs.max_x_nm} {obs.max_y_nm}")
        for ex in req.get("exit_pins", []):
            lines.append(f"EXIT\t{int(ex['x_nm'])}\t{int(ex['y_nm'])}\t{ex['side']}")
        for p in req["parts"]:
            has_other = 1 if p.get("other_pin") is not None else 0
            ox = int(p["other_pin"][0]) if has_other else 0
            oy = int(p["other_pin"][1]) if has_other else 0
            pb: BoundsNm = p["bounds"]
            lines.append(
                f"RPART\t{_sanitize_field(p['id'])}\t{_sanitize_field(p['net'])}\t"
                f"{pb.min_x_nm}\t{pb.min_y_nm}\t{pb.max_x_nm}\t{pb.max_y_nm}\t"
                f"{int(p['cx_nm'])}\t{int(p['cy_nm'])}\t"
                f"{int(p['pin'][0])}\t{int(p['pin'][1])}\t"
                f"{int(p['target'][0])}\t{int(p['target'][1])}\t"
                f"{has_other}\t{ox}\t{oy}\t"
                f"{1 if p.get('can_turn', True) else 0}\t"
                f"{1 if p.get('can_turn_180', True) else 0}\t"
                f"{1 if p.get('is_cap', False) else 0}\t"
                f"{int(p.get('priority', 5))}"
            )
        for id_a, id_b in req.get("pairs", []):
            lines.append(f"RPAIR\t{_sanitize_field(id_a)}\t{_sanitize_field(id_b)}")
        for chain in req.get("chains", []):
            if len(chain) >= 2:
                lines.append("RCHAIN\t" + "\t".join(_sanitize_field(x) for x in chain))
        lines.append("END")

        t0 = time.perf_counter()
        resp = self.send_frame("\n".join(lines))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not resp:
            raise RuntimeError("Empty RELAXED response")
        hdr = resp[0]
        if hdr.startswith("ERR "):
            raise RuntimeError(f"RELAXED ERR: {hdr[4:]}")
        if not hdr.startswith("OK_RELAXED "):
            raise RuntimeError(f"Unexpected RELAXED header: {hdr}")
        nums = [int(x) for x in hdr[len("OK_RELAXED "):].split()]
        moves: Dict[str, Tuple[int, int, int]] = {}
        for row in resp[1:]:
            if row.startswith("RMOVE\t"):
                cols = row.split("\t")
                moves[cols[4]] = (int(cols[1]), int(cols[2]), int(cols[3]))
        return {
            "moves": moves,
            "crossings": nums[1] if len(nums) > 1 else 0,
            "blocked_exits": nums[2] if len(nums) > 2 else 0,
            "crowded_pairs": nums[3] if len(nums) > 3 else 0,
            "total_wire_nm": nums[4] if len(nums) > 4 else 0,
            "duration_ms": dt_ms,
        }

    def route_3d(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Run `ROUTE3D ... END` on the Rust worker."""
        layers_csv = ",".join(str(int(l)) for l in req["layers"])
        win: BoundsNm = req["window"]
        usable: BoundsNm = req["usable"]
        lines: List[str] = [
            f"ROUTE3D {int(req['grid_nm'])} {int(req['track_width_nm'])} {int(req['clearance_nm'])} "
            f"{int(req['via_hole_nm'])} {int(req['via_diameter_nm'])} {1 if req.get('allow_vias', True) else 0} {layers_csv}",
            f"WINDOW {win.min_x_nm} {win.min_y_nm} {win.max_x_nm} {win.max_y_nm}",
            f"USABLE {usable.min_x_nm} {usable.min_y_nm} {usable.max_x_nm} {usable.max_y_nm}",
        ]
        for o in req.get("obstacles", []):
            ob: BoundsNm = o["bounds"]
            lines.append(
                f"OBS3D\t{int(o['layer'])}\t{_sanitize_field(o.get('net', ''))}\t"
                f"{ob.min_x_nm}\t{ob.min_y_nm}\t{ob.max_x_nm}\t{ob.max_y_nm}"
            )
        for p in req.get("pads", []):
            pb: BoundsNm = p["bounds"]
            bg: Optional[BoundsNm] = p.get("body_gap")
            gap_str = f"\t{bg.min_x_nm}\t{bg.min_y_nm}\t{bg.max_x_nm}\t{bg.max_y_nm}" if bg is not None else ""
            lines.append(
                f"PAD3D\t{_sanitize_field(p['id'])}\t{_sanitize_field(p['net'])}\t{int(p['layer'])}\t"
                f"{int(p['cx_nm'])}\t{int(p['cy_nm'])}\t"
                f"{pb.min_x_nm}\t{pb.min_y_nm}\t{pb.max_x_nm}\t{pb.max_y_nm}{gap_str}"
            )
        for c in req.get("connections", []):
            fb: BoundsNm = c["from_bounds"]
            tb: BoundsNm = c["to_bounds"]
            lines.append(
                f"CONN3D\t{_sanitize_field(c['id'])}\t{_sanitize_field(c['net'])}\t"
                f"{int(c['from_layer'])}\t{int(c['to_layer'])}\t"
                f"{int(c['fx_nm'])}\t{int(c['fy_nm'])}\t{int(c['tx_nm'])}\t{int(c['ty_nm'])}\t"
                f"{fb.min_x_nm}\t{fb.min_y_nm}\t{fb.max_x_nm}\t{fb.max_y_nm}\t"
                f"{tb.min_x_nm}\t{tb.min_y_nm}\t{tb.max_x_nm}\t{tb.max_y_nm}\t{int(c.get('priority', 10))}"
            )
        lines.append("END")

        t0 = time.perf_counter()
        resp = self.send_frame("\n".join(lines))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not resp:
            raise RuntimeError("Empty ROUTE3D response")
        hdr = resp[0]
        if hdr.startswith("ERR "):
            raise RuntimeError(f"ROUTE3D ERR: {hdr[4:]}")
        if not hdr.startswith("OK_ROUTE3D "):
            raise RuntimeError(f"Unexpected ROUTE3D header: {hdr}")

        tracks: List[Dict[str, Any]] = []
        vias: List[Dict[str, Any]] = []
        unresolved: List[Dict[str, Any]] = []
        wire_mm = 0.0
        for row in resp[1:]:
            cols = row.split("\t")
            tag = cols[0]
            if tag == "TRACK" and len(cols) >= 9:
                ax, ay, bx, by = int(cols[5]), int(cols[6]), int(cols[7]), int(cols[8])
                wire_mm += math.hypot(bx - ax, by - ay) / 1_000_000.0
                tracks.append(
                    {
                        "conn_id": cols[1],
                        "net": cols[2],
                        "layer": int(cols[3]),
                        "width_nm": int(cols[4]),
                        "ax_nm": ax,
                        "ay_nm": ay,
                        "bx_nm": bx,
                        "by_nm": by,
                    }
                )
            elif tag == "VIA" and len(cols) >= 9:
                vias.append(
                    {
                        "conn_id": cols[1],
                        "net": cols[2],
                        "x_nm": int(cols[3]),
                        "y_nm": int(cols[4]),
                        "from_layer": int(cols[7]),
                        "to_layer": int(cols[8]),
                    }
                )
            elif tag == "UNRESOLVED" and len(cols) >= 4:
                unresolved.append({"conn_id": cols[1], "net": cols[2], "reason": cols[3]})

        total_conns = len(req.get("connections", []))
        resolved_conns = max(0, total_conns - len(unresolved))
        return {
            "total_connections": total_conns,
            "resolved_connections": resolved_conns,
            "resolved_ratio": (resolved_conns / total_conns) if total_conns > 0 else 1.0,
            "num_tracks": len(tracks),
            "num_vias": len(vias),
            "num_unresolved": len(unresolved),
            "wirelength_mm": wire_mm,
            "tracks": tracks,
            "vias": vias,
            "unresolved": unresolved,
            "duration_ms": dt_ms,
        }


def snap_to_grid(val_nm: int, grid_nm: int = 50_800, origin_nm: int = 0) -> int:
    if grid_nm <= 1:
        return int(val_nm)
    # Exact nearest integer grid index (works symmetrically for negative coordinates too)
    diff = int(val_nm) - int(origin_nm)
    idx = (diff + grid_nm // 2) // grid_nm if diff >= 0 else -((-diff + grid_nm // 2) // grid_nm)
    return int(origin_nm) + idx * int(grid_nm)


def grid_index_range(
    low_nm: int,
    high_nm: int,
    grid_nm: int = 50_800,
    origin_nm: int = 0,
) -> Tuple[int, int]:
    """Exact integer grid index range [ceil((L-o)/g), floor((U-o)/g)] without floating-point drift.

    Returns (i_min, i_max). If i_min > i_max, no valid grid coordinate exists inside [low_nm, high_nm].
    """
    if grid_nm <= 1:
        return (int(low_nm) - int(origin_nm), int(high_nm) - int(origin_nm))
    g = int(grid_nm)
    lo = int(low_nm) - int(origin_nm)
    hi = int(high_nm) - int(origin_nm)
    # Exact integer ceil(lo / g) and floor(hi / g) for all signed integers
    i_min = -((-lo) // g)
    i_max = hi // g
    return (i_min, i_max)


def snap_and_clamp_to_grid(
    val_nm: int,
    low_nm: int,
    high_nm: int,
    grid_nm: int = 50_800,
    origin_nm: int = 0,
) -> Optional[int]:
    """Snap to nearest grid point strictly within [low_nm, high_nm] without ever leaving the grid.

    Returns None if no integer grid point exists within [low_nm, high_nm].
    """
    i_min, i_max = grid_index_range(low_nm, high_nm, grid_nm=grid_nm, origin_nm=origin_nm)
    if i_min > i_max:
        return None
    if grid_nm <= 1:
        return max(int(low_nm), min(int(high_nm), int(val_nm)))
    g = int(grid_nm)
    diff = int(val_nm) - int(origin_nm)
    idx = (diff + g // 2) // g if diff >= 0 else -((-diff + g // 2) // g)
    idx = max(i_min, min(i_max, idx))
    return int(origin_nm) + idx * g


def is_on_grid(val_nm: int, grid_nm: int = 50_800, origin_nm: int = 0) -> bool:
    if grid_nm <= 1:
        return True
    return ((int(val_nm) - int(origin_nm)) % int(grid_nm)) == 0


@dataclass
class LegalizePart:
    """Mutable placement state for zero-collision legalization in IC-canonical nm coords."""
    id: str
    cx_nm: int
    cy_nm: int
    half_w_nm: int
    half_h_nm: int
    layer: int  # 1 = Top (same as anchor), 2 = Bottom
    target_x_nm: int
    target_y_nm: int
    outward_nx: float
    outward_ny: float
    priority: int = 5

    def bounds(self) -> BoundsNm:
        return BoundsNm(
            self.cx_nm - self.half_w_nm,
            self.cy_nm - self.half_h_nm,
            self.cx_nm + self.half_w_nm,
            self.cy_nm + self.half_h_nm,
        )


@dataclass
class LegalizeResult:
    """Structured result of deterministic grid-exact zero-collision legalization."""
    status: str  # "ok" | "infeasible" | "budget_exceeded"
    parts: List[LegalizePart]
    collisions: int
    out_of_usable: int
    off_grid: int
    failed_part_ids: List[str] = field(default_factory=list)
    candidates_checked: int = 0
    reason: str = ""


def _push_box_clear(
    p: LegalizePart,
    obs: BoundsNm,
    gap_nm: int,
    usable: BoundsNm,
    grid_nm: int,
    prefer_x: float = 0.0,
    prefer_y: float = 0.0,
    origin_x_nm: int = 0,
    origin_y_nm: int = 0,
) -> bool:
    """Push `p` to nearest strictly on-grid, strictly inside-usable position clear of `obs` by `gap_nm`."""
    b = p.bounds()
    if b.clear_of(obs, gap_nm) and usable.contains(b):
        return False

    low_x = usable.min_x_nm + p.half_w_nm
    high_x = usable.max_x_nm - p.half_w_nm
    low_y = usable.min_y_nm + p.half_h_nm
    high_y = usable.max_y_nm - p.half_h_nm
    ix_min, ix_max = grid_index_range(low_x, high_x, grid_nm, origin_x_nm)
    iy_min, iy_max = grid_index_range(low_y, high_y, grid_nm, origin_y_nm)
    if ix_min > ix_max or iy_min > iy_max:
        return False

    g = max(1, int(grid_nm))
    cur_x = snap_and_clamp_to_grid(p.cx_nm, low_x, high_x, grid_nm, origin_x_nm)
    cur_y = snap_and_clamp_to_grid(p.cy_nm, low_y, high_y, grid_nm, origin_y_nm)
    if cur_x is None or cur_y is None:
        return False

    # Exact grid-aligned directional push targets (strictly clear by exact integer gap_nm)
    # Left:  nx + half_w + gap <= obs.min_x  =>  nx <= obs.min_x - gap - half_w  (use floor index!)
    # Right: nx - half_w >= obs.max_x + gap  =>  nx >= obs.max_x + gap + half_w  (use ceil index!)
    # Down:  ny + half_h + gap <= obs.min_y  =>  ny <= obs.min_y - gap - half_h  (use floor index!)
    # Up:    ny - half_h >= obs.max_y + gap  =>  ny >= obs.max_y + gap + half_h  (use ceil index!)
    cand_coords: List[Tuple[int, int]] = []
    # Left
    _, i_left = grid_index_range(low_x, obs.min_x_nm - gap_nm - p.half_w_nm, g, origin_x_nm)
    if ix_min <= i_left <= ix_max:
        cand_coords.append((origin_x_nm + i_left * g, cur_y))
    # Right
    i_right, _ = grid_index_range(obs.max_x_nm + gap_nm + p.half_w_nm, high_x, g, origin_x_nm)
    if ix_min <= i_right <= ix_max:
        cand_coords.append((origin_x_nm + i_right * g, cur_y))
    # Down
    _, i_down = grid_index_range(low_y, obs.min_y_nm - gap_nm - p.half_h_nm, g, origin_y_nm)
    if iy_min <= i_down <= iy_max:
        cand_coords.append((cur_x, origin_y_nm + i_down * g))
    # Up
    i_up, _ = grid_index_range(obs.max_y_nm + gap_nm + p.half_h_nm, high_y, g, origin_y_nm)
    if iy_min <= i_up <= iy_max:
        cand_coords.append((cur_x, origin_y_nm + i_up * g))

    best_pos: Optional[Tuple[float, int, int]] = None
    for nx, ny in cand_coords:
        nb = BoundsNm(nx - p.half_w_nm, ny - p.half_h_nm, nx + p.half_w_nm, ny + p.half_h_nm)
        if not usable.contains(nb) or not nb.clear_of(obs, gap_nm):
            continue
        move_cost = math.hypot(nx - p.cx_nm, ny - p.cy_nm)
        dot_pref = ((nx - p.cx_nm) * prefer_x + (ny - p.cy_nm) * prefer_y) * 0.15
        score = move_cost - dot_pref + 0.05 * math.hypot(nx - p.target_x_nm, ny - p.target_y_nm)
        if best_pos is None or score < best_pos[0]:
            best_pos = (score, nx, ny)
    if best_pos is not None and (best_pos[1] != p.cx_nm or best_pos[2] != p.cy_nm):
        p.cx_nm, p.cy_nm = best_pos[1], best_pos[2]
        return True
    return False


def count_layout_collisions(
    parts: Sequence[LegalizePart],
    anchor: BoundsNm,
    obstacles: Sequence[Tuple[int, BoundsNm]],
    anchor_layer: int = 1,
    gap_nm: int = 250_000,
) -> int:
    """Count any hard collisions (overlap or gap < gap_nm) on matching copper layers."""
    collisions = 0
    for i, p in enumerate(parts):
        bi = p.bounds()
        if p.layer == anchor_layer and not bi.clear_of(anchor, gap_nm):
            collisions += 1
        for olayer, ob in obstacles:
            if olayer == 0 or olayer == p.layer:
                if not bi.clear_of(ob, gap_nm):
                    collisions += 1
        for j in range(i + 1, len(parts)):
            pj = parts[j]
            if pj.layer == p.layer and not bi.clear_of(pj.bounds(), gap_nm):
                collisions += 1
    return collisions


def legalize_placement_checked(
    parts: List[LegalizePart],
    anchor: BoundsNm,
    obstacles: Sequence[Tuple[int, BoundsNm]],
    usable: BoundsNm,
    anchor_layer: int = 1,
    gap_nm: int = 300_000,
    grid_nm: int = 50_800,
    max_iters: int = 24,
    origin_x_nm: int = 0,
    origin_y_nm: int = 0,
    max_fallback_candidates: int = 60_000,
) -> LegalizeResult:
    """Deterministic, grid-exact, usable-bounded zero-collision projection onto `grid_nm` grid.

    Guarantees:
    - Never leaves a clamped coordinate off-grid (uses exact ceil/floor integer grid indices).
    - Enumerates every parity grid point (stride = 1 * grid_nm, never 2 * grid_nm).
    - Never places outside `usable`.
    - Explicitly distinguishes:
        * "ok": all parts on-grid, inside `usable`, zero collisions at exact `gap_nm`
        * "infeasible": provably no legal slot inside `usable` grid for >= 1 part
        * "budget_exceeded": fallback ring search hit `max_fallback_candidates` before exhaustion
    """
    if not parts:
        return LegalizeResult(status="ok", parts=parts, collisions=0, out_of_usable=0, off_grid=0)

    g = max(1, int(grid_nm))
    order = sorted(range(len(parts)), key=lambda idx: (-parts[idx].priority, parts[idx].id))

    # 0. Pre-check & snap-clamp every part onto exact valid integer grid inside `usable`
    infeasible_ids: List[str] = []
    for p in parts:
        low_x = usable.min_x_nm + p.half_w_nm
        high_x = usable.max_x_nm - p.half_w_nm
        low_y = usable.min_y_nm + p.half_h_nm
        high_y = usable.max_y_nm - p.half_h_nm
        sx = snap_and_clamp_to_grid(p.cx_nm, low_x, high_x, g, origin_x_nm)
        sy = snap_and_clamp_to_grid(p.cy_nm, low_y, high_y, g, origin_y_nm)
        if sx is None or sy is None:
            infeasible_ids.append(p.id)
        else:
            p.cx_nm, p.cy_nm = sx, sy

    if infeasible_ids:
        cols = count_layout_collisions(parts, anchor, obstacles, anchor_layer, gap_nm)
        oou = sum(1 for p in parts if not usable.contains(p.bounds()))
        og = sum(
            1
            for p in parts
            if not (is_on_grid(p.cx_nm, g, origin_x_nm) and is_on_grid(p.cy_nm, g, origin_y_nm))
        )
        return LegalizeResult(
            status="infeasible",
            parts=parts,
            collisions=cols,
            out_of_usable=oou,
            off_grid=og,
            failed_part_ids=infeasible_ids,
            reason=f"Part bounds exceed usable grid domain: {infeasible_ids}",
        )

    # 1. Iterative priority-aware grid push
    for _it in range(max_iters):
        moved = False
        for idx in order:
            p = parts[idx]
            if p.layer == anchor_layer:
                if _push_box_clear(p, anchor, gap_nm, usable, g, p.outward_nx, p.outward_ny, origin_x_nm, origin_y_nm):
                    moved = True
            for olayer, ob in obstacles:
                if olayer == 0 or olayer == p.layer:
                    if _push_box_clear(p, ob, gap_nm, usable, g, p.outward_nx, p.outward_ny, origin_x_nm, origin_y_nm):
                        moved = True

        for pos_i in range(len(order)):
            i = order[pos_i]
            pi = parts[i]
            for pos_j in range(pos_i + 1, len(order)):
                j = order[pos_j]
                pj = parts[j]
                if pi.layer != pj.layer:
                    continue
                bi, bj = pi.bounds(), pj.bounds()
                if bi.clear_of(bj, gap_nm):
                    continue
                if _push_box_clear(pj, bi, gap_nm, usable, g, pj.outward_nx, pj.outward_ny, origin_x_nm, origin_y_nm):
                    moved = True

        if not moved and count_layout_collisions(parts, anchor, obstacles, anchor_layer, gap_nm) == 0:
            break

    # 2. Exact unit-stride integer-grid spiral fallback strictly inside `usable`
    total_checked = 0
    failed_ids: List[str] = []
    hit_budget = False
    if (
        count_layout_collisions(parts, anchor, obstacles, anchor_layer, gap_nm) > 0
        or any(not usable.contains(p.bounds()) for p in parts)
        or any(not (is_on_grid(p.cx_nm, g, origin_x_nm) and is_on_grid(p.cy_nm, g, origin_y_nm)) for p in parts)
    ):
        placed_boxes: List[Tuple[int, BoundsNm]] = [(anchor_layer, anchor)] + list(obstacles)
        for idx in order:
            p = parts[idx]
            bi = p.bounds()
            ok = (
                usable.contains(bi)
                and is_on_grid(p.cx_nm, g, origin_x_nm)
                and is_on_grid(p.cy_nm, g, origin_y_nm)
                and all((ol != 0 and ol != p.layer) or bi.clear_of(ob, gap_nm) for ol, ob in placed_boxes)
            )
            if ok:
                placed_boxes.append((p.layer, bi))
                continue

            low_x = usable.min_x_nm + p.half_w_nm
            high_x = usable.max_x_nm - p.half_w_nm
            low_y = usable.min_y_nm + p.half_h_nm
            high_y = usable.max_y_nm - p.half_h_nm
            ix_min, ix_max = grid_index_range(low_x, high_x, g, origin_x_nm)
            iy_min, iy_max = grid_index_range(low_y, high_y, g, origin_y_nm)
            if ix_min > ix_max or iy_min > iy_max:
                failed_ids.append(p.id)
                continue

            orig_x, orig_y = p.cx_nm, p.cy_nm
            ix0 = max(ix_min, min(ix_max, (orig_x - origin_x_nm + g // 2) // g))
            iy0 = max(iy_min, min(iy_max, (orig_y - origin_y_nm + g // 2) // g))
            ix_tgt = max(ix_min, min(ix_max, (p.target_x_nm - origin_x_nm + g // 2) // g))

            # Precompute exact blocked integer-grid index rectangles for every relevant obstacle.
            # Center (nx, ny) is NOT clear of `ob` iff:
            #   ob.min_x - gap - hw + 1 <= nx <= ob.max_x + gap + hw - 1  AND  same in Y.
            hw, hh = p.half_w_nm, p.half_h_nm
            blocked_rects: List[Tuple[int, int, int, int]] = []
            for ol, ob in placed_boxes:
                if ol != 0 and ol != p.layer:
                    continue
                b_ix0, b_ix1 = grid_index_range(ob.min_x_nm - gap_nm - hw + 1, ob.max_x_nm + gap_nm + hw - 1, g, origin_x_nm)
                if b_ix0 > b_ix1 or b_ix1 < ix_min or b_ix0 > ix_max:
                    continue
                b_iy0, b_iy1 = grid_index_range(ob.min_y_nm - gap_nm - hh + 1, ob.max_y_nm + gap_nm + hh - 1, g, origin_y_nm)
                if b_iy0 > b_iy1 or b_iy1 < iy_min or b_iy0 > iy_max:
                    continue
                blocked_rects.append((max(ix_min, b_ix0), max(iy_min, b_iy0), min(ix_max, b_ix1), min(iy_max, b_iy1)))

            # Sweep rows outward from iy0 (exact 1*grid_nm unit stride — covers 100% odd & even parity!)
            found: Optional[Tuple[float, int, int, BoundsNm]] = None
            part_budget_exhausted = False
            max_dy = max(iy0 - iy_min, iy_max - iy0)

            for dy_step in range(0, max_dy + 1):
                # Branch-and-bound lower bound on move cost for this row distance
                row_dist_lb = max(0, dy_step - 1) * g
                if found is not None and row_dist_lb >= found[0]:
                    break
                row_cands = [iy0] if dy_step == 0 else []
                if dy_step > 0:
                    if iy0 - dy_step >= iy_min:
                        row_cands.append(iy0 - dy_step)
                    if iy0 + dy_step <= iy_max:
                        row_cands.append(iy0 + dy_step)

                for iy in row_cands:
                    total_checked += 1
                    if total_checked > max_fallback_candidates:
                        part_budget_exhausted = True
                        break

                    # Collect & merge blocked X-intervals on row iy
                    ivs = [(r[0], r[2]) for r in blocked_rects if r[1] <= iy <= r[3]]
                    if not ivs:
                        free_ivs = [(ix_min, ix_max)]
                    else:
                        ivs.sort()
                        free_ivs = []
                        cur = ix_min
                        for a, b in ivs:
                            if a > cur:
                                free_ivs.append((cur, a - 1))
                            if b + 1 > cur:
                                cur = b + 1
                            if cur > ix_max:
                                break
                        if cur <= ix_max:
                            free_ivs.append((cur, ix_max))

                    if not free_ivs:
                        continue

                    ny = origin_y_nm + iy * g
                    for f0, f1 in free_ivs:
                        # Objective on [f0, f1] is convex: optimum is near ix0 or ix_tgt (or endpoints)
                        cand_ixs = {max(f0, min(f1, ix0)), max(f0, min(f1, ix_tgt))}
                        for ix in cand_ixs:
                            nx = origin_x_nm + ix * g
                            cost = math.hypot(nx - orig_x, ny - orig_y) + 0.1 * math.hypot(
                                nx - p.target_x_nm, ny - p.target_y_nm
                            )
                            if found is None or cost < found[0]:
                                found = (cost, nx, ny, BoundsNm(nx - hw, ny - hh, nx + hw, ny + hh))

                if part_budget_exhausted:
                    break

            if found is not None:
                p.cx_nm, p.cy_nm = found[1], found[2]
                placed_boxes.append((p.layer, found[3]))
            else:
                failed_ids.append(p.id)
                if part_budget_exhausted:
                    hit_budget = True

    # 3. Independent final verification (board usable + exact grid + exact clearance)
    cols = count_layout_collisions(parts, anchor, obstacles, anchor_layer, gap_nm)
    oou = sum(1 for p in parts if not usable.contains(p.bounds()))
    og = sum(
        1
        for p in parts
        if not (is_on_grid(p.cx_nm, g, origin_x_nm) and is_on_grid(p.cy_nm, g, origin_y_nm))
    )
    if not failed_ids and cols == 0 and oou == 0 and og == 0:
        status = "ok"
        reason = ""
    elif hit_budget:
        status = "budget_exceeded"
        reason = f"Search budget ({max_fallback_candidates}) exceeded for parts={failed_ids}"
    else:
        status = "infeasible"
        reason = f"No legal on-grid slot inside usable for parts={failed_ids} (cols={cols}, oou={oou}, og={og})"

    return LegalizeResult(
        status=status,
        parts=parts,
        collisions=cols,
        out_of_usable=oou,
        off_grid=og,
        failed_part_ids=failed_ids,
        candidates_checked=total_checked,
        reason=reason,
    )


def legalize_placement(
    parts: List[LegalizePart],
    anchor: BoundsNm,
    obstacles: Sequence[Tuple[int, BoundsNm]],
    usable: BoundsNm,
    anchor_layer: int = 1,
    gap_nm: int = 300_000,
    grid_nm: int = 50_800,
    max_iters: int = 24,
    return_result: bool = False,
) -> Any:
    """Deterministic priority-aware zero-collision projection onto exact `grid_nm` grid.

    Set `return_result=True` to receive `LegalizeResult` distinguishing ok/infeasible/budget_exceeded.
    """
    res = legalize_placement_checked(
        parts=parts,
        anchor=anchor,
        obstacles=obstacles,
        usable=usable,
        anchor_layer=anchor_layer,
        gap_nm=gap_nm,
        grid_nm=grid_nm,
        max_iters=max_iters,
    )
    return res if return_result else res.parts
