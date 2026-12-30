# -*- coding: utf-8 -*-
r"""Shared S5-Audited Utilities for Micro v4.0 (`next5_upgrade/micro/`).

Implements all mandatory P0 safeguards from `SCRATCH_AUDIT_MACRO_MICRO.md` strictly in isolation
without modifying `packages/`, `release/`, `tools/pcb-layout-gen-lab/`, or `next4_colab/`:
  - [U-P0-2] `apply_c4_sample_s5_fixed`: C4 rotation with explicit fixed-obstacle `(1, 0)` orientation lock.
  - [U-P0-2] `compute_s5_clean_state_physics_losses`: Exact discrete-marginal rotated-AABB & same-layer
             repulsion (`p_same`, `p_even`/`p_odd`, smooth `t` ramp `((t-0.50)/0.35).clamp(0,1)`),
             zero `p8 @ LUT` zero-bbox/through-hole degeneracy, and `pm==0` orientation masking on `pair_edges`.
  - [U-P0-6] `snap_flow_output_checked_p0c`: Computes `proj_disp_mm` strictly by `ref` identity BEFORE
             chain slot-swapping (fixes S5 P0-C post-swap displacement corruption).
  - [U-P0-6] `VerifiedEdaCoreWorker` & `VerifiedPersistentRustPool`: Strict `VERIFY_V1` parser +
             exact header/line/field-count assertions + cross-platform per-frame watchdog timeout & respawn.
  - [U-P0-6] `verify_p0a_zero_phantom_edges`, `verify_p0b_gt_tamper_invariance`,
             `verify_z_rel_bottom_anchor_convention`: Hard 3-CAD fixture integrity audits.
"""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import math
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.bench_rust_100 import evaluate_placement_on_fixture
from src.common import mm_to_nm, nm_to_mm, rotated_rect_half_extents
from src.layout_tensors import apply_d4_sample, build_flow_cond_and_adj, fixture_to_layout_sample
from src.model_critic import abs_relu
from src.model_flow_v3 import y5_to_xy_and_zrel_np
from src.rust_bridge import (
    BoundsNm,
    EdaCoreWorker,
    LegalizePart,
    _sanitize_field,
    legalize_placement_checked,
)


# =============================================================================
# 1. [U-P0-2] S5-Fixed C4 Augmentation & Clean-State Discrete-Marginal Physics
# =============================================================================

def apply_c4_sample_s5_fixed(sample: Dict[str, Any], rot_k: int) -> Dict[str, Any]:
    """Proper C4 rotation (`rot_k in 0..3`) enforcing S5 §2.4 fixed-obstacle non-double-swap invariant."""
    rk = int(rot_k) % 4
    if rk == 0:
        return sample
    out = apply_d4_sample(sample, rk, allow_mirror=False)
    swap_mask = (out["node_type"] == 0) | (out["node_type"] == 3)
    if np.any(swap_mask):
        fp = out["fixed_pose"].copy()
        fp[swap_mask, 2] = 1.0
        fp[swap_mask, 3] = 0.0
        out["fixed_pose"] = fp
    return out


def compute_s5_clean_state_physics_losses(
    cond: torch.Tensor,
    fixed_pose: torch.Tensor,
    xy_hat_1: torch.Tensor,
    z_logits: torch.Tensor,
    y1: torch.Tensor,
    node_mask: torch.Tensor,
    mov_mask: torch.Tensor,
    polarity_mask: torch.Tensor,
    pair_edges: torch.Tensor,
    chain_links: torch.Tensor,
    t: Optional[torch.Tensor] = None,
    usable_margin_10mm: float = 2.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """S5-Fixed clean-state physics loss (`SCRATCH_AUDIT_MACRO_MICRO.md` [U-P0-2]):
      1. Exact discrete-marginal rotated-AABB repulsion using `p_even`/`p_odd` and `p_same`/`p_opp`
         directly from `p8 = softmax(z_logits)` — eliminates `p8 @ LUT` zero-bbox & fake through-hole bugs!
      2. Smooth time ramp `w_t = ((t - 0.50) / 0.35).clamp(0, 1)` instead of hard `t > 0.80` cliff.
      3. Masks `polarity_mask == 0` nodes out of `pair_edges` orientation consistency (`2:4`) so
         fallback parts never leak arbitrary 180-deg orientation into symmetry supervision!
    """
    bsz, n_nodes, _ = cond.shape
    m_mask = mov_mask.unsqueeze(-1)  # [B, N, 1]
    pin_xy = cond[..., 39:41]
    lw = cond[..., 36:38]
    anchor_hw = cond[..., 48:50]
    obs_mask = cond[..., 35] * node_mask  # [B, N], node_type == 3 (fixed obstacle)

    mov_world_xy = pin_xy + xy_hat_1  # [B, N, 2]
    xy = m_mask * mov_world_xy + (1.0 - m_mask) * fixed_pose[..., 0:2]

    # Exact discrete marginal probabilities over 8 C_4 x Z_2 classes (NEVER collapses to 0!)
    p8 = F.softmax(z_logits.float(), dim=-1)  # [B, N, 8]
    p_same_mov = p8[..., 0:4].sum(dim=-1)  # [B, N]
    p_opp_mov = p8[..., 4:8].sum(dim=-1)   # [B, N]
    p_even_mov = p8[..., 0] + p8[..., 2] + p8[..., 4] + p8[..., 6]  # 0 / 180 deg
    p_odd_mov = p8[..., 1] + p8[..., 3] + p8[..., 5] + p8[..., 7]   # 90 / 270 deg

    w_mov = p_even_mov * lw[..., 0] + p_odd_mov * lw[..., 1]  # [B, N]
    h_mov = p_odd_mov * lw[..., 0] + p_even_mov * lw[..., 1]  # [B, N]

    # Fixed nodes keep exact fixed_pose orientation (anchor & obstacles have (1,0) after S5 D4 fix)
    cs_fix = fixed_pose[..., 2:4]
    u_fix = cs_fix / torch.sqrt((cs_fix * cs_fix).sum(dim=-1, keepdim=True) + 1e-6)
    ax_f = abs_relu(u_fix[..., 0])
    ay_f = abs_relu(u_fix[..., 1])
    w_fix = ax_f * lw[..., 0] + ay_f * lw[..., 1]
    h_fix = ay_f * lw[..., 0] + ax_f * lw[..., 1]

    w_eff = mov_mask * w_mov + (1.0 - mov_mask) * w_fix  # [B, N]
    h_eff = mov_mask * h_mov + (1.0 - mov_mask) * h_fix  # [B, N]

    mov_cnt_b = mov_mask.sum(dim=1).clamp_min(1.0)  # [B]

    # 1a. Movable-Anchor keepout repulsion (exact same-layer prob = p_same_mov)
    anc_xy = fixed_pose[:, 0:1, 0:2]
    ov_ax = F.relu(0.5 * (anchor_hw[..., 0] + w_eff) + 0.03 - abs_relu(xy[..., 0] - anc_xy[..., 0]))
    ov_ay = F.relu(0.5 * (anchor_hw[..., 1] + h_eff) + 0.03 - abs_relu(xy[..., 1] - anc_xy[..., 1]))
    anc_rep_b = (ov_ax * ov_ay * p_same_mov * mov_mask).sum(dim=1) / mov_cnt_b

    # 1b. Pairwise overlap matrix [B, N, N]
    dxy_ij = xy.unsqueeze(2) - xy.unsqueeze(1)  # [B, N, N, 2]
    abs_dx = abs_relu(dxy_ij[..., 0])
    abs_dy = abs_relu(dxy_ij[..., 1])
    req_x = 0.5 * (w_eff.unsqueeze(2) + w_eff.unsqueeze(1)) + 0.03
    req_y = 0.5 * (h_eff.unsqueeze(2) + h_eff.unsqueeze(1)) + 0.03
    ov_area_ij = F.relu(req_x - abs_dx) * F.relu(req_y - abs_dy)

    # Exact movable-movable same-layer probability: P(L_i == L_j) = p_same_i*p_same_j + p_opp_i*p_opp_j
    same_mov_mov = p_same_mov.unsqueeze(2) * p_same_mov.unsqueeze(1) + p_opp_mov.unsqueeze(2) * p_opp_mov.unsqueeze(1)
    eye = torch.eye(n_nodes, device=cond.device, dtype=cond.dtype).unsqueeze(0)
    mov_mov_mask = mov_mask.unsqueeze(2) * mov_mask.unsqueeze(1) * (1.0 - eye)
    mov_mov_rep_b = 0.5 * (ov_area_ij * same_mov_mov * mov_mov_mask).sum(dim=(1, 2)) / mov_cnt_b

    # 1c. Movable-Fixed Obstacle repulsion: true through-hole obs (|lay| < 0.1) collide with both layers;
    # single-layer obs collide strictly with p_same (lay > 0) or p_opp (lay < 0)
    obs_lay = fixed_pose[..., 4]  # [B, N] (+1 same, -1 opp, 0 through-hole)
    is_th_obs = (obs_lay.abs() < 0.1).float()
    is_same_obs = (obs_lay >= 0.1).float()
    is_opp_obs = (obs_lay <= -0.1).float()
    same_mov_obs = (
        is_th_obs.unsqueeze(1)
        + p_same_mov.unsqueeze(2) * is_same_obs.unsqueeze(1)
        + p_opp_mov.unsqueeze(2) * is_opp_obs.unsqueeze(1)
    )
    mov_obs_mask = mov_mask.unsqueeze(2) * obs_mask.unsqueeze(1)
    obs_rep_b = (ov_area_ij * same_mov_obs * mov_obs_mask).sum(dim=(1, 2)) / mov_cnt_b

    # 1d. Usable boundary soft keep-in penalty (+/- 22 mm around anchor)
    lim_x = 0.5 * anchor_hw[..., 0] + float(usable_margin_10mm)
    lim_y = 0.5 * anchor_hw[..., 1] + float(usable_margin_10mm)
    ov_bx = F.relu(abs_relu(xy[..., 0] - anc_xy[..., 0]) + 0.5 * w_eff - lim_x)
    ov_by = F.relu(abs_relu(xy[..., 1] - anc_xy[..., 1]) + 0.5 * h_eff - lim_y)
    bound_rep_b = ((ov_bx * ov_bx + ov_by * ov_by) * mov_mask).sum(dim=1) / mov_cnt_b

    rep_per_graph = (anc_rep_b + mov_mov_rep_b + obs_rep_b + 0.5 * bound_rep_b) * 10.0  # [B]
    if t is not None:
        t_flat = t.reshape(bsz)
        w_t = ((t_flat - 0.50) / 0.35).clamp(0.0, 1.0).to(rep_per_graph.dtype)
        loss_rep = (rep_per_graph * w_t).mean()
    else:
        loss_rep = rep_per_graph.mean()

    # 2. Symmetric pair consistency: XY on all pairs, orientation ONLY where BOTH parts have polarity_mask > 0.5!
    if pair_edges.shape[0] > 0:
        pb, pa, pc = pair_edges[:, 0], pair_edges[:, 1], pair_edges[:, 2]
        xy_diff_pred = xy_hat_1[pb, pa] - xy_hat_1[pb, pc]
        xy_diff_gt = y1[pb, pa, 0:2] - y1[pb, pc, 0:2]
        loss_sym_xy = F.smooth_l1_loss(xy_diff_pred, xy_diff_gt, beta=0.05)

        both_pol = (polarity_mask[pb, pa] > 0.5) & (polarity_mask[pb, pc] > 0.5)
        if bool(both_pol.any().item()):
            cos_lut = torch.tensor([1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0], device=cond.device, dtype=torch.float32)
            sin_lut = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0], device=cond.device, dtype=torch.float32)
            e_cos = (p8 * cos_lut).sum(dim=-1)
            e_sin = (p8 * sin_lut).sum(dim=-1)
            cs_pred = torch.stack([e_cos, e_sin], dim=-1)
            cs_diff_pred = cs_pred[pb[both_pol], pa[both_pol]] - cs_pred[pb[both_pol], pc[both_pol]]
            cs_diff_gt = y1[pb[both_pol], pa[both_pol], 2:4] - y1[pb[both_pol], pc[both_pol], 2:4]
            loss_sym_cs = F.smooth_l1_loss(cs_diff_pred, cs_diff_gt, beta=0.05)
            loss_sym = 0.5 * (loss_sym_xy + loss_sym_cs)
        else:
            loss_sym = loss_sym_xy
    else:
        loss_sym = torch.zeros((), device=cond.device)

    # 3. RC/LC chain radial ordering loss
    if chain_links.shape[0] > 0:
        cb, ci, cj = chain_links[:, 0], chain_links[:, 1], chain_links[:, 2]
        di = torch.sqrt((xy_hat_1[cb, ci] ** 2).sum(dim=-1) + 1e-6)
        dj = torch.sqrt((xy_hat_1[cb, cj] ** 2).sum(dim=-1) + 1e-6)
        loss_chain = F.relu(di - dj + 0.02).mean()
    else:
        loss_chain = torch.zeros((), device=cond.device)

    return loss_rep, loss_sym, loss_chain


# =============================================================================
# 2. [U-P0-6] P0-C Pre-Swap Legalizer (`proj_disp_mm` by `ref` identity!)
# =============================================================================

def snap_flow_output_checked_p0c(
    fx: Dict[str, Any],
    y_mov: np.ndarray,
    legalize: bool = True,
    enforce_polarity: bool = True,
    force_anchor_layer: bool = False,
    enforce_chains: bool = True,
) -> Tuple[List[Dict[str, Any]], np.ndarray, Dict[str, Any]]:
    """Decode Flow output [N_p, 5] -> grid-exact checked poses with TRUE S5 P0-C pre-swap `proj_disp_mm` by `ref`."""
    n_p = len(fx["parts"])
    anchor_layer = fx["anchor_layer"]
    other_layer = 2 if anchor_layer == 1 else 1

    decoded_cxy: List[Tuple[float, float]] = []
    snapped_cs: List[Tuple[float, float]] = []
    raw_layers: List[int] = []
    # S5 P0-C FIX: record raw pre-swap model output coordinates keyed by component `ref` BEFORE chain slot-swapping!
    raw_pre_swap_by_ref: Dict[str, Tuple[int, int]] = {}

    for i, pm in enumerate(fx["parts"]):
        px_mm = nm_to_mm(pm["target_pin_x_nm"])
        py_mm = nm_to_mm(pm["target_pin_y_nm"])
        cx_mm = px_mm + float(y_mov[i, 0]) * 10.0
        cy_mm = py_mm + float(y_mov[i, 1]) * 10.0
        c_raw, s_raw = float(y_mov[i, 2]), float(y_mov[i, 3])
        if abs(c_raw) >= abs(s_raw):
            sc, ss = (1.0 if c_raw >= 0.0 else -1.0, 0.0)
        else:
            sc, ss = (0.0, 1.0 if s_raw >= 0.0 else -1.0)
        decoded_cxy.append((cx_mm, cy_mm))
        snapped_cs.append((sc, ss))
        lay = anchor_layer if force_anchor_layer else (anchor_layer if float(y_mov[i, 4]) >= 0.0 else other_layer)
        raw_layers.append(lay)
        raw_pre_swap_by_ref[pm["ref"]] = (mm_to_nm(cx_mm), mm_to_nm(cy_mm))

    if enforce_chains and fx.get("chains"):
        ref_to_idx = {pm["ref"]: idx for idx, pm in enumerate(fx["parts"])}
        for ch in fx["chains"]:
            idxs = [ref_to_idx[r] for r in ch if r in ref_to_idx]
            if len(idxs) < 2:
                continue
            pm0 = fx["parts"][idxs[0]]
            tx0 = nm_to_mm(pm0["target_pin_x_nm"])
            ty0 = nm_to_mm(pm0["target_pin_y_nm"])
            slots = [
                (decoded_cxy[idx][0], decoded_cxy[idx][1], snapped_cs[idx], raw_layers[idx])
                for idx in idxs
            ]
            slots_sorted = sorted(
                slots,
                key=lambda sl: (0 if sl[3] == anchor_layer else 1, math.hypot(sl[0] - tx0, sl[1] - ty0)),
            )
            for idx, sl in zip(idxs, slots_sorted):
                decoded_cxy[idx] = (sl[0], sl[1])
                snapped_cs[idx] = sl[2]
                raw_layers[idx] = sl[3]

    post_swap_cxy_nm: List[Tuple[int, int]] = []
    lparts: List[LegalizePart] = []
    for i, pm in enumerate(fx["parts"]):
        cx_mm, cy_mm = decoded_cxy[i]
        sc, ss = snapped_cs[i]
        deg = math.degrees(math.atan2(ss, sc))
        hx_mm, hy_mm = rotated_rect_half_extents(nm_to_mm(pm["body_len_nm"]), nm_to_mm(pm["body_wid_nm"]), deg)
        cx_nm, cy_nm = mm_to_nm(cx_mm), mm_to_nm(cy_mm)
        post_swap_cxy_nm.append((cx_nm, cy_nm))
        lparts.append(
            LegalizePart(
                id=pm["ref"],
                cx_nm=cx_nm,
                cy_nm=cy_nm,
                half_w_nm=max(100_000, mm_to_nm(hx_mm)),
                half_h_nm=max(100_000, mm_to_nm(hy_mm)),
                layer=raw_layers[i],
                target_x_nm=pm["target_pin_x_nm"],
                target_y_nm=pm["target_pin_y_nm"],
                outward_nx=pm["outward_nx"],
                outward_ny=pm["outward_ny"],
                priority=pm["priority"],
            )
        )

    leg_info: Dict[str, Any] = {
        "status": "ok",
        "collisions": 0,
        "out_of_usable": 0,
        "off_grid": 0,
        "proj_disp_mm": 0.0,
        "proj_disp_post_swap_mm": 0.0,
    }
    if legalize:
        obs = [(o["layer"], o["bounds"]) for o in fx["fixed_obstacles"]]
        lres = legalize_placement_checked(
            lparts,
            anchor=fx["anchor_bounds_nm"],
            obstacles=obs,
            usable=fx["usable_nm"],
            anchor_layer=anchor_layer,
            gap_nm=300_000,
            grid_nm=50_800,
        )
        leg_info["status"] = lres.status
        leg_info["collisions"] = lres.collisions
        leg_info["out_of_usable"] = lres.out_of_usable
        leg_info["off_grid"] = lres.off_grid

    # True pre-swap identity displacement by `lp.id` (ref)
    pre_swap_disps = [
        math.hypot(lp.cx_nm - raw_pre_swap_by_ref[lp.id][0], lp.cy_nm - raw_pre_swap_by_ref[lp.id][1]) / 1e6
        for lp in lparts
    ]
    post_swap_disps = [
        math.hypot(lp.cx_nm - px, lp.cy_nm - py) / 1e6
        for lp, (px, py) in zip(lparts, post_swap_cxy_nm)
    ]
    leg_info["proj_disp_mm"] = float(np.mean(pre_swap_disps)) if pre_swap_disps else 0.0
    leg_info["proj_disp_post_swap_mm"] = float(np.mean(post_swap_disps)) if post_swap_disps else 0.0

    poses: List[Dict[str, Any]] = []
    y_legal = np.zeros((n_p, 5), dtype=np.float32)
    for i, (pm, lp, (sc, ss)) in enumerate(zip(fx["parts"], lparts, snapped_cs)):
        if enforce_polarity:
            vx = nm_to_mm(pm["target_pin_x_nm"] - lp.cx_nm)
            vy = nm_to_mm(pm["target_pin_y_nm"] - lp.cy_nm)
            vn = math.hypot(vx, vy)
            if vn > 0.25 and (sc * (vx / vn) + ss * (vy / vn)) < -0.55:
                sc, ss = -sc, -ss
        poses.append(
            {
                "cx_nm": lp.cx_nm,
                "cy_nm": lp.cy_nm,
                "cos_rot": sc,
                "sin_rot": ss,
                "layer": lp.layer,
            }
        )
        y_legal[i, 0] = (nm_to_mm(lp.cx_nm) - nm_to_mm(pm["target_pin_x_nm"])) * 0.1
        y_legal[i, 1] = (nm_to_mm(lp.cy_nm) - nm_to_mm(pm["target_pin_y_nm"])) * 0.1
        y_legal[i, 2] = sc
        y_legal[i, 3] = ss
        y_legal[i, 4] = 1.0 if lp.layer == anchor_layer else -1.0

    return poses, y_legal, leg_info


# =============================================================================
# 3. [U-P0-6] Hardened `VerifiedEdaCoreWorker` (VERIFY_V1 + Watchdog Timeout)
# =============================================================================

class VerifiedEdaCoreWorker(EdaCoreWorker):
    """S5-hardened persistent `--serve` Rust worker with:
      1. Cross-platform per-frame watchdog timeout (kills & respawns hung worker cleanly on Windows & Linux).
      2. Strict `OK_ROUTE3D` header count verification & zero tolerance for malformed `TRACK`/`VIA`/`UNRESOLVED` rows.
      3. Full `VERIFY_V1` frame parsing & invariants (`complete==1`, `spacing_pass==1`, `connected==expected-unresolved`).
    """

    def __init__(self, bin_path: Path, frame_timeout_sec: float = 20.0) -> None:
        super().__init__(bin_path=bin_path)
        self.frame_timeout_sec = float(frame_timeout_sec)
        self._line_q: Optional["queue.Queue[Optional[str]]"] = None
        self._reader_thread: Optional[threading.Thread] = None

    def _start_reader(self, proc: subprocess.Popen[str]) -> None:
        q: "queue.Queue[Optional[str]]" = queue.Queue()
        assert proc.stdout is not None
        stdout = proc.stdout

        def _pump() -> None:
            try:
                for ln in stdout:
                    q.put(ln)
            finally:
                q.put(None)

        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        self._line_q = q
        self._reader_thread = t

    def _ensure_started(self) -> subprocess.Popen[str]:
        need_start = self._proc is None or self._proc.poll() is not None
        proc = super()._ensure_started()
        if need_start or self._line_q is None:
            self._start_reader(proc)
        return proc

    def close(self) -> None:
        super().close()
        self._line_q = None
        self._reader_thread = None

    def send_frame(self, payload: str, retries: int = 1) -> List[str]:
        if not payload.endswith("\n"):
            payload += "\n"
        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            proc = self._ensure_started()
            assert proc.stdin is not None and self._line_q is not None
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
                lines: List[str] = []
                deadline = time.monotonic() + self.frame_timeout_sec
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(f"eda-core-cli frame timed out after {self.frame_timeout_sec:.1f}s")
                    try:
                        line = self._line_q.get(timeout=rem)
                    except queue.Empty as exc:
                        raise TimeoutError(f"eda-core-cli readline timed out after {self.frame_timeout_sec:.1f}s") from exc
                    if line is None:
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

    def route_3d(self, req: Dict[str, Any]) -> Dict[str, Any]:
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
        resp = self.send_frame("\n".join(lines), retries=1)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not resp:
            raise RuntimeError("Empty ROUTE3D response")
        hdr = resp[0]
        if hdr.startswith("ERR "):
            raise RuntimeError(f"ROUTE3D ERR: {hdr[4:]}")
        if not hdr.startswith("OK_ROUTE3D "):
            raise RuntimeError(f"Unexpected ROUTE3D header: {hdr}")

        hdr_parts = hdr.split()
        if len(hdr_parts) < 4:
            raise RuntimeError(f"Malformed OK_ROUTE3D header: {hdr}")
        hdr_tracks = int(hdr_parts[1])
        hdr_vias = int(hdr_parts[2])
        hdr_unr = int(hdr_parts[3])

        tracks: List[Dict[str, Any]] = []
        vias: List[Dict[str, Any]] = []
        unresolved: List[Dict[str, Any]] = []
        verify_v1: Optional[Dict[str, Any]] = None
        wire_mm = 0.0

        for row in resp[1:]:
            cols = row.split("\t")
            tag = cols[0]
            if tag == "TRACK":
                if len(cols) < 9:
                    raise RuntimeError(f"Malformed TRACK frame ({len(cols)} cols): {row!r}")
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
            elif tag == "VIA":
                if len(cols) < 9:
                    raise RuntimeError(f"Malformed VIA frame ({len(cols)} cols): {row!r}")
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
            elif tag == "UNRESOLVED":
                if len(cols) < 4:
                    raise RuntimeError(f"Malformed UNRESOLVED frame ({len(cols)} cols): {row!r}")
                unresolved.append({"conn_id": cols[1], "net": cols[2], "reason": cols[3]})
            elif tag == "VERIFY_V1":
                if len(cols) < 9:
                    raise RuntimeError(f"Malformed VERIFY_V1 frame ({len(cols)} cols): {row!r}")
                verify_v1 = {
                    "expected_edges": int(cols[1]),
                    "connected_edges": int(cols[2]),
                    "complete": int(cols[3]),
                    "conflicts": None if cols[4] == "-" else int(cols[4]),
                    "conflicts_lower_bound": int(cols[5]),
                    "spacing_pass": int(cols[6]),
                    "checked_pairs": int(cols[7]),
                    "stop_reason": cols[8],
                }

        # Strict S5 §2.6 protocol integrity assertions
        if len(tracks) != hdr_tracks or len(vias) != hdr_vias or len(unresolved) != hdr_unr:
            raise RuntimeError(
                f"ROUTE3D count mismatch: hdr=({hdr_tracks},{hdr_vias},{hdr_unr}) "
                f"parsed=({len(tracks)},{len(vias)},{len(unresolved)})"
            )
        total_conns = len(req.get("connections", []))
        resolved_conns = max(0, total_conns - len(unresolved))
        if verify_v1 is None:
            raise RuntimeError("Missing mandatory VERIFY_V1 frame from eda-core-cli ROUTE3D!")
        if verify_v1["expected_edges"] != total_conns:
            raise RuntimeError(f"VERIFY_V1 expected_edges={verify_v1['expected_edges']} != total_conns={total_conns}")
        if verify_v1["connected_edges"] != (verify_v1["expected_edges"] - len(unresolved)):
            raise RuntimeError(
                f"VERIFY_V1 connected_edges={verify_v1['connected_edges']} != expected-unresolved={verify_v1['expected_edges']-len(unresolved)}"
            )

        verify_ok = (verify_v1["complete"] == 1) and (verify_v1["spacing_pass"] == 1)
        return {
            "total_connections": total_conns,
            "resolved_connections": resolved_conns if verify_ok else 0,
            "resolved_ratio": ((resolved_conns / total_conns) if total_conns > 0 else 1.0) if verify_ok else 0.0,
            "num_tracks": len(tracks),
            "num_vias": len(vias),
            "num_unresolved": len(unresolved),
            "wirelength_mm": wire_mm,
            "tracks": tracks,
            "vias": vias,
            "unresolved": unresolved,
            "verify_v1": verify_v1,
            "verify_v1_ok": verify_ok,
            "duration_ms": dt_ms,
        }


class VerifiedPersistentRustPool:
    """Thread-safe pool of `VerifiedEdaCoreWorker` instances using S5 P0-C pre-swap legalizer & VERIFY_V1."""

    def __init__(self, eda_cli: Path, num_workers: int = 8, frame_timeout_sec: float = 20.0) -> None:
        self.eda_cli = Path(eda_cli)
        self.num_workers = max(1, int(num_workers))
        self.frame_timeout_sec = float(frame_timeout_sec)
        self._q: "queue.Queue[VerifiedEdaCoreWorker]" = queue.Queue()
        self._workers: List[VerifiedEdaCoreWorker] = []
        for _ in range(self.num_workers):
            w = VerifiedEdaCoreWorker(self.eda_cli, frame_timeout_sec=self.frame_timeout_sec)
            assert w.ping(), f"VerifiedEdaCoreWorker ping failed: {self.eda_cli}"
            self._workers.append(w)
            self._q.put(w)
        self._exec = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)
        self.verify_v1_checks = 0
        self.verify_v1_failures = 0
        self.timeouts = 0

    def _eval_one(self, task: Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]) -> Dict[str, Any]:
        fx, spec, y5_mov, force_same_layer = task
        poses, y_leg, leg_info = snap_flow_output_checked_p0c(
            fx,
            y5_mov,
            legalize=True,
            enforce_polarity=True,
            force_anchor_layer=force_same_layer,
            enforce_chains=True,
        )
        w = self._q.get()
        try:
            try:
                ev = evaluate_placement_on_fixture(
                    w,
                    fx,
                    poses,
                    mode="strict",
                    strict_spec=spec,
                    proj_disp_mm=float(leg_info["proj_disp_mm"]),
                    legalize_ok=(leg_info["status"] == "ok"),
                )
                self.verify_v1_checks += 1
                ev["legalize_status"] = leg_info["status"]
                ev["proj_disp_post_swap_mm"] = float(leg_info["proj_disp_post_swap_mm"])
                ev["y_leg"] = np.asarray(y_leg, dtype=np.float32)
                return ev
            except TimeoutError:
                self.timeouts += 1
                tot_c = len(spec["connections_spec"])
                return {
                    "fixture_id": fx["fixture_id"],
                    "board_id": fx.get("board_id", fx["fixture_id"]),
                    "family": fx["family"],
                    "zero_collision_300um": False,
                    "zero_collision_0mm": False,
                    "strict_feasible_300um": False,
                    "strict_feasible_0um": False,
                    "resolved_conns": 0,
                    "total_conns": tot_c,
                    "resolved_ratio": 0.0,
                    "num_vias": 0,
                    "wirelength_mm": 0.0,
                    "proj_disp_mm": float(leg_info["proj_disp_mm"]),
                    "chain_ok": 0,
                    "chain_total": len([ch for ch in fx.get("chains", []) if len(ch) >= 2]),
                    "reward_strict": -1.0,
                    "legalize_status": "rust_timeout",
                    "y_leg": np.asarray(y_leg, dtype=np.float32),
                }
        finally:
            self._q.put(w)

    def eval_batch(self, tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]]) -> List[Dict[str, Any]]:
        return list(self._exec.map(self._eval_one, tasks))

    def close(self) -> None:
        self._exec.shutdown(wait=True)
        for w in self._workers:
            w.close()


# =============================================================================
# 4. [U-P0-6] S5 Fixture Integrity Audits (P0-A, P0-B GT-Tamper, Bottom-Anchor z_rel)
# =============================================================================

def verify_p0a_zero_phantom_edges(items: List[Dict[str, Any]]) -> Dict[str, int]:
    """Assert ZERO 2-hop anchor-net-mismatch phantom edges remain across all `strict_spec_v2` items."""
    checked_edges = 0
    phantom_found = 0
    for it in items:
        fx = it["fx"]
        aps = fx["anchor_pads"]
        sp2 = it["strict_spec_v2"]
        for cs in sp2["connections_spec"]:
            checked_edges += 1
            if cs.get("from_kind") == "anchor":
                ap_idx = int(cs["from_ap_idx"])
                if str(aps[ap_idx].get("net_name", "")) != str(cs.get("net", "")):
                    phantom_found += 1
    if phantom_found > 0:
        raise AssertionError(f"S5 P0-A FAILED: {phantom_found}/{checked_edges} phantom 2-hop anchor edges found!")
    return {"checked_edges": checked_edges, "phantom_edges": phantom_found}


def _model_input_sha256(sample: Dict[str, Any]) -> str:
    cond, adj = build_flow_cond_and_adj(sample)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(cond, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(sample["fixed_pose"], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(adj, dtype=np.float32).tobytes())
    return h.hexdigest()


def verify_p0b_gt_tamper_invariance(items: List[Dict[str, Any]], max_check: int = 40) -> Dict[str, int]:
    """S5 P0-B (`test_01`): shift hidden GT `(gt_cx_nm, gt_cy_nm)` to `(1e12, 1e12)` & flip `gt_layer`;
    assert 0/N SHA-256 diffs on model inputs (`cond_feats`, `fixed_pose`, `adj`)!
    """
    diffs = 0
    checked = 0
    for it in items[:max_check]:
        fx = it["fx"]
        s_orig = fixture_to_layout_sample(fx)
        fx_tampered = copy.deepcopy(fx)
        for pm in fx_tampered["parts"]:
            pm["gt_cx_nm"] = 1_000_000_000_000
            pm["gt_cy_nm"] = 1_000_000_000_000
            pm["gt_layer"] = 2 if int(pm["gt_layer"]) == 1 else 1
            pm["gt_cos"] = -float(pm["gt_cos"])
            pm["gt_sin"] = -float(pm["gt_sin"])
        s_tamp = fixture_to_layout_sample(fx_tampered)
        if _model_input_sha256(s_orig) != _model_input_sha256(s_tamp):
            diffs += 1
        checked += 1
    if diffs > 0:
        raise AssertionError(f"S5 P0-B GT-tamper invariance FAILED: {diffs}/{checked} inputs changed under GT tamper!")
    return {"checked_fixtures": checked, "gt_tamper_diffs": diffs}


def verify_z_rel_bottom_anchor_convention(samples: List[Dict[str, Any]]) -> Dict[str, int]:
    """Assert `z_rel` strictly follows relative same-layer convention (`b_rel=0` iff `same_layer>=0`)
    even on `anchor_layer==2` bottom-side ICs (zero double-mirror bug!).
    """
    n_total_mov = 0
    n_bottom_anchor = 0
    mismatches = 0
    for s in samples:
        y_gt = s["y_gt"]
        _, z_from_y5 = y5_to_xy_and_zrel_np(y_gt)
        same_layer_bool = y_gt[:, 4] >= 0.0
        b_rel = (z_from_y5 >> 2) & 1
        if int(s.get("anchor_layer", 1)) == 2:
            n_bottom_anchor += 1
        n_total_mov += len(z_from_y5)
        if not bool(np.all((b_rel == 0) == same_layer_bool)):
            mismatches += 1
    if mismatches > 0:
        raise AssertionError(f"z_rel bottom-anchor convention mismatch on {mismatches} samples!")
    return {"checked_samples": len(samples), "bottom_anchor_samples": n_bottom_anchor, "checked_movables": n_total_mov, "mismatches": mismatches}


def check_onnx_zero_competitor_strings(onnx_model: Any) -> List[str]:
    """[X-P0-7] Audit exported ONNX graph/metadata for forbidden competitor strings."""
    bad_terms = ("kicad", "ngspice")
    hits: List[str] = []
    texts: List[str] = [
        str(onnx_model.doc_string or ""),
        str(onnx_model.producer_name or ""),
        str(onnx_model.graph.name or ""),
        str(onnx_model.graph.doc_string or ""),
    ]
    for mp in onnx_model.metadata_props:
        texts.append(f"{mp.key}={mp.value}")
    for inp in onnx_model.graph.input:
        texts.append(inp.name)
    for out in onnx_model.graph.output:
        texts.append(out.name)
    for node in onnx_model.graph.node:
        texts.append(node.name)
        texts.extend(node.input)
        texts.extend(node.output)
    for txt in texts:
        low = txt.lower()
        for term in bad_terms:
            if term in low:
                hits.append(f"{term}:{txt[:64]}")
    return hits
