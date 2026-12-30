"""Stage C-Data: 8-Mode Real PCB Hardware Degradation Generator & Critic Dataset.

Implements the 8 real PCB failure modes from ROUTE12_SPEC.md:
  0. rc_t_stub
  1. decoupling_order_inverted
  2. decoupling_pushed_far
  3. diff_symmetry_broken
  4. pad_polarity_flipped
  5. self_gnd_blocking
  6. clock_exit_blocked
  7. misaligned (crowded overlap or messy alignment)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import DEFECT_CLASSES
from .layout_tensors import apply_d4_sample, assemble_full_pose, build_cond_and_adj


def _mov_world_xy(sample: Dict[str, Any], y_mov: np.ndarray) -> np.ndarray:
    n_p = sample["n_mov"]
    return sample["pin_xy"][1 : 1 + n_p] + y_mov[:, 0:2]


def _mov_pin_dist(sample: Dict[str, Any], y_mov: np.ndarray) -> np.ndarray:
    return np.hypot(y_mov[:, 0], y_mov[:, 1])


def _decode_cap_log(nf32: np.ndarray) -> float:
    # node_feats[16] is log10_cap_valid, node_feats[17] is normalized log10(C)
    if nf32[16] > 0.5:
        return float(nf32[17])
    return float(nf32[11]) * 0.5  # fallback to length proxy


def find_applicable_defects(sample: Dict[str, Any]) -> Dict[int, List[Any]]:
    """Identify which of the 8 degradation modes cleanly apply to `sample` without false positives."""
    n_p = sample["n_mov"]
    y_gt = sample["y_gt"]
    nf = sample["node_feats_32"][1 : 1 + n_p]
    topo = sample["topo_feats"][1 : 1 + n_p]
    lw = sample["intrinsic_lw"][1 : 1 + n_p]
    dists = _mov_pin_dist(sample, y_gt)
    xy = _mov_world_xy(sample, y_gt)
    edges = sample["edges_u8"]

    # Build quick adjacency between movable passives
    sig_pairs = set()
    pwr_or_chain_pairs = set()
    for rel, u, v in edges:
        if 1 <= u <= n_p and 1 <= v <= n_p:
            a, b = u - 1, v - 1
            if rel == 0:
                sig_pairs.add((min(a, b), max(a, b)))
            elif rel in (1, 5):
                pwr_or_chain_pairs.add((min(a, b), max(a, b)))

    app: Dict[int, List[Any]] = {}

    # 0. rc_t_stub: feed resistor sits behind a filter capacitor (d_feed > d_cap)
    rc_cands: List[Tuple[int, int]] = []
    for ch in sample["chains"]:
        if len(ch) >= 2 and topo[ch[-1], 2] < -0.5:
            feed_i, cap_i = ch[-1], ch[0]
            if dists[feed_i] > dists[cap_i] + 0.01:
                rc_cands.append((feed_i, cap_i))
    if not rc_cands:
        for a, b in sig_pairs | pwr_or_chain_pairs:
            # One is R/FB/L (cats 1,3,4), other is C (cat 2)
            for r_i, c_i in ((a, b), (b, a)):
                if (nf[r_i, 1] > 0.5 or nf[r_i, 4] > 0.5) and nf[c_i, 2] > 0.5:
                    if dists[r_i] > dists[c_i] + 0.04:
                        rc_cands.append((r_i, c_i))
    if rc_cands:
        app[0] = rc_cands

    # 1. decoupling_order_inverted: small HF cap closer than larger Bulk cap on same rail/pin
    dec_cands: List[Tuple[int, int]] = []
    for ch in sample["chains"]:
        caps = [idx for idx in ch if nf[idx, 2] > 0.5]
        if len(caps) >= 2:
            c_hf, c_bulk = caps[0], caps[-1]
            if dists[c_bulk] > dists[c_hf] + 0.02:
                dec_cands.append((c_hf, c_bulk))
    if not dec_cands:
        for a, b in pwr_or_chain_pairs:
            if nf[a, 2] > 0.5 and nf[b, 2] > 0.5:
                sa, sb = _decode_cap_log(nf[a]), _decode_cap_log(nf[b])
                la, lb = lw[a, 0], lw[b, 0]
                if sa < sb - 0.08 or la < lb - 0.03:
                    hf_i, bk_i = a, b
                elif sb < sa - 0.08 or lb < la - 0.03:
                    hf_i, bk_i = b, a
                else:
                    continue
                if dists[bk_i] > dists[hf_i] + 0.02:
                    dec_cands.append((hf_i, bk_i))
    if dec_cands:
        app[1] = dec_cands

    # 2. decoupling_pushed_far: close passive (< 5.0 mm from pin) pushed 3-8 mm outward
    far_cands = [i for i in range(n_p) if dists[i] < 0.50]
    if far_cands:
        app[2] = far_cands

    # 3. diff_symmetry_broken: matched symmetric pair in sample["pairs"]
    sym_cands: List[Tuple[int, int]] = []
    for a, b in sample["pairs"]:
        if a < n_p and b < n_p:
            dot_rot = abs(float(y_gt[a, 2] * y_gt[b, 2] + y_gt[a, 3] * y_gt[b, 3]))
            if dot_rot > 0.70 and abs(float(dists[a] - dists[b])) < 0.18:
                sym_cands.append((a, b))
    if sym_cands:
        app[3] = sym_cands

    # 4. pad_polarity_flipped: target_pad faces pin cleanly in GT (aux_pin_dot > 0.25)
    pol_cands = [i for i in range(n_p) if float(sample["aux_pin_dot"][i]) > 0.25 and sample["pad_span"][1 + i] > 0.02]
    if pol_cands:
        app[4] = pol_cands

    # 5. self_gnd_blocking: cap/passive rotated 90 deg so other_pad blocks inline sightline
    gnd_cands = [
        i
        for i in range(n_p)
        if (sample["chain_next_idx"][i] >= 0 or nf[i, 2] > 0.5)
        and sample["pad_span"][1 + i] > 0.03
        and float(sample["aux_pin_dot"][i]) > 0.15
    ]
    if gnd_cands:
        app[5] = gnd_cands

    # 6. clock_exit_blocked: unoccupied signal/clock exit corridor exists
    if sample["n_exit"] >= 1:
        ex_xy = sample["fixed_pose"][1 + n_p : 1 + n_p + sample["n_exit"], 0:2]
        exit_cands: List[Tuple[int, int]] = []
        for i in range(n_p):
            for e_idx in range(sample["n_exit"]):
                # Ensure passive i wasn't already sitting on exit corridor e_idx in GT
                if math.hypot(float(xy[i, 0] - ex_xy[e_idx, 0]), float(xy[i, 1] - ex_xy[e_idx, 1])) > 0.18:
                    exit_cands.append((i, e_idx))
        if exit_cands:
            app[6] = exit_cands

    # 7. misaligned: always applicable when n_p >= 3
    if n_p >= 3:
        app[7] = list(range(n_p))

    return app


def apply_degradation_modes(
    sample: Dict[str, Any],
    modes: Sequence[int],
    rng: np.random.Generator,
    applicable: Optional[Dict[int, List[Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, List[int]]:
    """Apply 1 or more degradation modes to GT y_gt, returning:
    (y_neg [N_p, 5], defect_labels [N_p, 8], severity_scalar, applied_modes).
    """
    if applicable is None:
        applicable = find_applicable_defects(sample)

    n_p = sample["n_mov"]
    y_neg = sample["y_gt"].copy()
    defect_labels = np.zeros((n_p, 8), dtype=np.float32)
    pin_xy = sample["pin_xy"][1 : 1 + n_p]
    pin_norm = sample["pin_normal"][1 : 1 + n_p]
    applied: List[int] = []
    severity = 0.0

    for m in modes:
        cands = applicable.get(m)
        if not cands:
            continue

        if m == 0:  # rc_t_stub: swap feed resistor and inner cap
            feed_i, cap_i = cands[int(rng.integers(len(cands)))]
            w_feed = pin_xy[feed_i] + y_neg[feed_i, 0:2]
            w_cap = pin_xy[cap_i] + y_neg[cap_i, 0:2]
            y_neg[feed_i, 0:2] = np.clip(w_cap - pin_xy[feed_i], -2.0, 2.0)
            y_neg[cap_i, 0:2] = np.clip(w_feed - pin_xy[cap_i], -2.0, 2.0)
            defect_labels[feed_i, 0] = 1.0
            applied.append(0)
            severity += 0.95

        elif m == 1:  # decoupling_order_inverted: swap HF cap and Bulk cap
            hf_i, bk_i = cands[int(rng.integers(len(cands)))]
            w_hf = pin_xy[hf_i] + y_neg[hf_i, 0:2]
            w_bk = pin_xy[bk_i] + y_neg[bk_i, 0:2]
            y_neg[hf_i, 0:2] = np.clip(w_bk - pin_xy[hf_i], -2.0, 2.0)
            y_neg[bk_i, 0:2] = np.clip(w_hf - pin_xy[bk_i], -2.0, 2.0)
            defect_labels[hf_i, 1] = 1.0
            defect_labels[bk_i, 1] = 1.0
            applied.append(1)
            severity += 0.85

        elif m == 2:  # decoupling_pushed_far: push 3.5-8.0 mm outward along pin normal
            i = cands[int(rng.integers(len(cands)))]
            push = float(rng.uniform(0.35, 0.80))  # 3.5-8.0 mm in 10mm units
            nx, ny = float(pin_norm[i, 0]), float(pin_norm[i, 1])
            if math.hypot(nx, ny) < 0.5:
                vx, vy = float(y_neg[i, 0]), float(y_neg[i, 1])
                vn = max(1e-4, math.hypot(vx, vy))
                nx, ny = vx / vn, vy / vn
            y_neg[i, 0] = float(np.clip(y_neg[i, 0] + push * nx, -2.0, 2.0))
            y_neg[i, 1] = float(np.clip(y_neg[i, 1] + push * ny, -2.0, 2.0))
            defect_labels[i, 2] = 1.0
            applied.append(2)
            severity += 0.85

        elif m == 3:  # diff_symmetry_broken: shift/rotate one leg of symmetric pair
            a, b = cands[int(rng.integers(len(cands)))]
            leg = a if rng.random() < 0.5 else b
            if rng.random() < 0.55:
                # Shift 1.8-4.0 mm asymmetrically
                shift = float(rng.uniform(0.18, 0.40))
                ang = float(rng.uniform(0, 2 * math.pi))
                y_neg[leg, 0] = float(np.clip(y_neg[leg, 0] + shift * math.cos(ang), -2.0, 2.0))
                y_neg[leg, 1] = float(np.clip(y_neg[leg, 1] + shift * math.sin(ang), -2.0, 2.0))
            else:
                # Rotate 90 deg relative to partner
                c0, s0 = float(y_neg[leg, 2]), float(y_neg[leg, 3])
                y_neg[leg, 2], y_neg[leg, 3] = -s0, c0
            defect_labels[leg, 3] = 1.0
            applied.append(3)
            severity += 0.80

        elif m == 4:  # pad_polarity_flipped: rotate 180 deg so target pad faces AWAY from pin
            i = cands[int(rng.integers(len(cands)))]
            y_neg[i, 2] = -y_neg[i, 2]
            y_neg[i, 3] = -y_neg[i, 3]
            defect_labels[i, 4] = 1.0
            applied.append(4)
            severity += 0.70

        elif m == 5:  # self_gnd_blocking: rotate 90 deg + slight nudge so other_pad blocks line-of-sight
            i = cands[int(rng.integers(len(cands)))]
            sign_rot = 1.0 if rng.random() < 0.5 else -1.0
            c0, s0 = float(y_neg[i, 2]), float(y_neg[i, 3])
            # Rotate by +/- 90 deg AND place so other_pad intrudes toward pin/chain
            nc, ns = -sign_rot * s0, sign_rot * c0
            y_neg[i, 2], y_neg[i, 3] = nc, ns
            # Nudge slightly so other_pad sits squarely along pin-to-target_pad line
            hs = 0.5 * float(sample["pad_span"][1 + i])
            y_neg[i, 0] = float(np.clip(y_neg[i, 0] + hs * nc * 0.8, -2.0, 2.0))
            y_neg[i, 1] = float(np.clip(y_neg[i, 1] + hs * ns * 0.8, -2.0, 2.0))
            defect_labels[i, 5] = 1.0
            applied.append(5)
            severity += 0.75

        elif m == 6:  # clock_exit_blocked: slide passive into exit corridor
            i, e_idx = cands[int(rng.integers(len(cands)))]
            ex_node = 1 + n_p + e_idx
            ex_pin = sample["pin_xy"][ex_node]
            ex_norm = sample["pin_normal"][ex_node]
            dist_along = float(rng.uniform(0.10, 0.22))  # 1.0-2.2 mm into corridor
            target_w = ex_pin + dist_along * ex_norm
            y_neg[i, 0:2] = np.clip(target_w - pin_xy[i], -2.0, 2.0)
            defect_labels[i, 6] = 1.0
            applied.append(6)
            severity += 0.90

        elif m == 7:  # misaligned: jitter 2..min(6, n_p) passives + slight rotation tilt
            k = int(rng.integers(2, min(6, n_p) + 1))
            chosen = rng.choice(cands, size=k, replace=False)
            for i in chosen:
                jit_x = float(rng.uniform(-0.11, 0.11))
                jit_y = float(rng.uniform(-0.11, 0.11))
                if abs(jit_x) < 0.05 and abs(jit_y) < 0.05:
                    jit_x = 0.08 if jit_x >= 0 else -0.08
                y_neg[i, 0] = float(np.clip(y_neg[i, 0] + jit_x, -2.0, 2.0))
                y_neg[i, 1] = float(np.clip(y_neg[i, 1] + jit_y, -2.0, 2.0))
                # Slight off-axis rotation mismatch (18-42 deg)
                ang = math.radians(float(rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 42.0)))
                ca, sa = math.cos(ang), math.sin(ang)
                c0, s0 = float(y_neg[i, 2]), float(y_neg[i, 3])
                y_neg[i, 2] = c0 * ca - s0 * sa
                y_neg[i, 3] = c0 * sa + s0 * ca
                defect_labels[i, 7] = 1.0
            applied.append(7)
            severity += 0.75

    return y_neg, defect_labels, min(2.0, severity), applied


def build_fixed_critic_eval_set(
    samples: List[Dict[str, Any]],
    max_per_mode: int = 350,
    seed: int = 202612,
) -> List[Dict[str, Any]]:
    """Build deterministic held-out single-mode & multi-mode evaluation pairs (y_pos vs y_neg)."""
    rng = np.random.default_rng(seed)
    mode_counts = {m: 0 for m in range(8)}
    eval_items: List[Dict[str, Any]] = []

    order = rng.permutation(len(samples))
    for s_idx in order:
        s = samples[int(s_idx)]
        app = find_applicable_defects(s)
        if not app:
            continue
        # Prioritize rare modes (rc_t_stub, decoupling_order_inverted, diff_symmetry_broken)
        avail = sorted(app.keys(), key=lambda m: (mode_counts[m], m))
        picked_m = avail[0]
        if mode_counts[picked_m] >= max_per_mode:
            # Also add some multi-defect combinations up to 400
            if len(eval_items) >= max_per_mode * 8 + 400:
                break
            multi = list(rng.choice(list(app.keys()), size=min(2, len(app)), replace=False))
            y_neg, d_lbl, sev, app_modes = apply_degradation_modes(s, multi, rng, applicable=app)
            eval_mode_name = "multi_defect"
        else:
            y_neg, d_lbl, sev, app_modes = apply_degradation_modes(s, [picked_m], rng, applicable=app)
            if not app_modes:
                continue
            mode_counts[picked_m] += 1
            eval_mode_name = DEFECT_CLASSES[picked_m]

        eval_items.append(
            {
                "sample": s,
                "y_pos": s["y_gt"],
                "y_neg": y_neg,
                "defect_labels_neg": d_lbl,
                "severity": sev,
                "eval_mode": eval_mode_name,
                "applied_modes": app_modes,
            }
        )
    return eval_items
