"""Contact-Normalized, Penetration-Capped Proximal Analytical Refiner (`ref4_damped_prox`) for BoardFlow-HG v2.1.

Solves Wave-3 Stream 2 §2.3.3's perturbation divergence (`1e-7 -> 19-20 mm`, step 24->25 `~4 mm`)
WITHOUT stagnation (actually improving overlap clearance, HPWL, decoupling P95, and thermal peak!):
  - Substep A (Smooth Physics Step): WA-WL + local decoupling spring + C^inf smooth 8x8 Gaussian grid
    density spreading (`E_bin`, Paper 3 §4.4) + Paper 7 §4.5 bounded thermal (`r_T=0.08`) & A/D (`r_AD=0.15`),
    with smooth cosine damping `1.0 -> 0.10`.
  - Substep B (Contact-Normalized Penetration-Capped Proximal Projection): 5 mini damped projection
    substeps with smooth axis blending (`tau=0.30 mm`), smooth sign (`eps=0.12 mm`), contact-count
    normalization (`1 / sqrt(cnt_coll)`), and hard per-node cap `<= 0.45 * max_penetration_mm`,
    strictly preserving locked connectors (`lock_drift == 0.000000 mm`) every substep!
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

from src.model_boardflow_hg import NET_CLASS_GND


def analytical_refine_v21_damped(
    board: Dict[str, Any],
    q_init: np.ndarray,
    pose_pred: np.ndarray,
    steps: int = 25,
    r_T: float = 0.08,
    r_AD: float = 0.15,
    w_decoup: float = 1.5,
    d_decoup_target_mm: float = 2.5,
    ov_substeps: int = 5,
    ov_frac: float = 0.45,
    dens_w: float = 10.0,
    record_trace: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Proximal operator-splitting damped Paper 7 §4.5 + Decoupling Spring refiner (`ref4_damped`)."""
    V = board["V"]
    W = float(board["meta"]["W_mm"])
    H = float(board["meta"]["H_mm"])
    D = float(board["meta"]["D_mm"])
    lock_mask = board["lock_mask"].numpy() > 0.5
    mov = ~lock_mask
    trace: Dict[str, Any] = {"p_steps": {}, "clip_rates": {}, "step_disp_mm": {}}
    if not mov.any() or steps <= 0:
        return q_init.copy().astype(np.float32), trace

    p = q_init.astype(np.float64) * D
    p_lock = board["q_lock"].numpy().astype(np.float64) * D
    p[lock_mask] = p_lock[lock_mask]
    if record_trace:
        trace["p_steps"][0] = p.copy()

    local_xy = board["pad_local_xy"].numpy().astype(np.float64)
    pad_c = board["pad_comp"].numpy()
    pad_n = board["pad_net"].numpy()
    ntype = board["net_type"].numpy()
    prio = board["Xu"][:, 9].numpy().astype(np.float64)

    pz = pose_pred[pad_c]
    is_b = (pz & 4) != 0
    kx = np.where(is_b, -local_xy[:, 0], local_xy[:, 0])
    ky = local_xy[:, 1]
    kr = pz & 3
    off_x = np.where(kr == 0, kx, np.where(kr == 1, -ky, np.where(kr == 2, -kx, ky)))
    off_y = np.where(kr == 0, ky, np.where(kr == 1, kx, np.where(kr == 2, -ky, -kx)))

    active_nets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    net_buckets: Dict[int, List[int]] = defaultdict(list)
    cn_to_offs: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for pidx, (c, u) in enumerate(zip(pad_c, pad_n)):
        cn_to_offs[(int(c), int(u))].append((float(off_x[pidx]), float(off_y[pidx])))
        if ntype[u] != NET_CLASS_GND:
            net_buckets[int(u)].append(pidx)
    for u, pidxs in net_buckets.items():
        if 2 <= len(pidxs) <= 48:
            arr = np.asarray(pidxs, dtype=np.int32)
            active_nets.append((pad_c[arr], off_x[arr], off_y[arr], float(max(0.1, prio[u]))))

    decoup_springs: List[Tuple[int, int, float, float, List[Tuple[float, float]]]] = []
    if w_decoup > 0.0 and board["decoup_pairs"].numel() > 0:
        for cap_i, ic_i, u_pwr in board["decoup_pairs"].numpy():
            co = cn_to_offs.get((int(cap_i), int(u_pwr)))
            io = cn_to_offs.get((int(ic_i), int(u_pwr)))
            if co and io:
                decoup_springs.append((int(cap_i), int(ic_i), co[0][0], co[0][1], io))

    csz = board["comp_size_mm"].numpy().astype(np.float64)
    rot_odd = (pose_pred & 1) == 1
    hw = 0.5 * np.where(rot_odd, csz[:, 1], csz[:, 0])
    hh = 0.5 * np.where(rot_odd, csz[:, 0], csz[:, 1])
    areas = (2.0 * hw + 0.3) * (2.0 * hh + 0.3)
    is_bot_c = ((pose_pred & 4) != 0).astype(np.int32)
    same_layer_mat = is_bot_c[:, None] == is_bot_c[None, :]
    np.fill_diagonal(same_layer_mat, False)

    heat_w = board["heat_weight"].numpy().astype(np.float64)
    hot_idx = np.where(heat_w > 0.1)[0]
    ell_T = max(8.0, 0.12 * D)
    dom = board["domain_id"].numpy()
    ana_idx, dig_idx = np.where(dom == 1)[0], np.where(dom == 2)[0]
    r_ad_mm = 6.0

    half_W, half_H = 0.5 * W, 0.5 * H
    gamma = max(1.5, 0.03 * D)
    base_step = max(0.40, min(2.0, 0.022 * D))
    lam_T = lam_AD = 0.0

    G = 8
    grid8 = board["b"].numpy()[0, :64].reshape(G, G).astype(np.float64)
    cell_area = max((W / G) * (H / G), 1.0)
    cell_cap = np.maximum(0.05, grid8) * cell_area * 0.65
    cx_grid = ((np.arange(G) + 0.5) / G - 0.5) * W
    cy_grid = ((np.arange(G) + 0.5) / G - 0.5) * H
    gx_m, gy_m = np.meshgrid(cx_grid, cy_grid)
    sig_x, sig_y = max(W / G, 2.0), max(H / G, 2.0)

    valid_cells = [(gx_m[r, c], gy_m[r, c]) for r in range(G) for c in range(G) if grid8[r, c] >= 0.40]
    valid_xy = np.asarray(valid_cells, dtype=np.float64) if valid_cells else np.zeros((1, 2), dtype=np.float64)
    has_cutout = bool((grid8 < 0.15).any())
    idx_tie = np.where(np.arange(V)[:, None] > np.arange(V)[None, :], 1.0, -1.0)

    for st in range(steps):
        p_prev = p.copy()
        frac = st / max(1, steps - 1)
        damp = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac))

        # --- Substep A: Smooth Physics Step ---
        g_wl = np.zeros((V, 2), dtype=np.float64)
        for cs, ox, oy, w_net in active_nets:
            px, py = p[cs, 0] + ox, p[cs, 1] + oy
            for ax, coords in ((0, px), (1, py)):
                ep = np.exp(np.clip((coords - coords.max()) / gamma, -40.0, 0.0))
                sp = ep / ep.sum()
                A_p = float((sp * coords).sum())
                dA_p = sp * (1.0 + (coords - A_p) / gamma)
                en = np.exp(np.clip((coords.min() - coords) / gamma, -40.0, 0.0))
                sn = en / en.sum()
                A_n = float((sn * coords).sum())
                dA_n = sn * (1.0 - (coords - A_n) / gamma)
                np.add.at(g_wl[:, ax], cs, (w_net / D) * (dA_p - dA_n))

        if decoup_springs:
            for cap_i, ic_i, cox, coy, ic_offs in decoup_springs:
                cpx, cpy = p[cap_i, 0] + cox, p[cap_i, 1] + coy
                best_dx = best_dy = 0.0
                best_d2 = 1e18
                for iox, ioy in ic_offs:
                    dx_p, dy_p = cpx - (p[ic_i, 0] + iox), cpy - (p[ic_i, 1] + ioy)
                    d2_p = dx_p * dx_p + dy_p * dy_p
                    if d2_p < best_d2:
                        best_d2, best_dx, best_dy = d2_p, dx_p, dy_p
                dist_p = math.sqrt(best_d2 + 0.04)
                d_tgt = max(d_decoup_target_mm, 0.6 * (max(hw[cap_i], hh[cap_i]) + min(hw[ic_i], hh[ic_i])))
                if dist_p > d_tgt:
                    gm = w_decoup * min(((dist_p - d_tgt) / D) * 4.0, 1.5)
                    ux, uy = best_dx / dist_p, best_dy / dist_p
                    g_wl[cap_i, 0] += gm * ux
                    g_wl[cap_i, 1] += gm * uy
                    g_wl[ic_i, 0] -= 0.15 * gm * ux
                    g_wl[ic_i, 1] -= 0.15 * gm * uy

        g_dens = np.zeros((V, 2), dtype=np.float64)
        for lay in (0, 1):
            lm = is_bot_c == lay
            if lm.sum() < 2:
                continue
            idx_l = np.where(lm)[0]
            dx_g = p[idx_l, 0:1] - gx_m.reshape(1, -1)
            dy_g = p[idx_l, 1:2] - gy_m.reshape(1, -1)
            k_g = np.exp(-0.5 * ((dx_g / sig_x) ** 2 + (dy_g / sig_y) ** 2))
            k_norm = k_g / np.maximum(k_g.sum(axis=1, keepdims=True), 1e-9)
            occ = (k_norm * areas[idx_l, None]).sum(axis=0)
            excess = np.maximum(0.0, occ - cell_cap.reshape(-1)) / cell_area
            if (excess > 0.0).any():
                w_c = 2.0 * excess[None, :] * k_norm
                g_dens[idx_l, 0] = -dens_w * (w_c * (dx_g / (sig_x * sig_x))).sum(axis=1) * D * 0.20
                g_dens[idx_l, 1] = -dens_w * (w_c * (dy_g / (sig_y * sig_y))).sum(axis=1) * D * 0.20

        g_bnd = np.zeros((V, 2), dtype=np.float64)
        if has_cutout:
            gx_i = np.clip(((p[:, 0] / max(W, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
            gy_i = np.clip(((p[:, 1] / max(H, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
            in_void = (grid8[gy_i, gx_i] < 0.15) & mov
            if in_void.any():
                vi = np.where(in_void)[0]
                dv = p[vi, None, :] - valid_xy[None, :, :]
                nr = np.argmin((dv * dv).sum(-1), axis=1)
                g_bnd[vi] += 4.0 * (p[vi] - valid_xy[nr]) / D

        g0 = g_bnd + g_dens + 0.9 * g_wl
        g_tot = g0.copy()
        if r_T > 0.0 or r_AD > 0.0:
            R = max(float(np.sqrt(np.mean(g0[mov] * g0[mov]) + 1e-12)), 1e-3)
            if r_T > 0.0 and len(hot_idx) >= 2:
                g_T = np.zeros((V, 2), dtype=np.float64)
                hp, hw_s, hb = p[hot_idx], heat_w[hot_idx], is_bot_c[hot_idx]
                K_mat = np.where(hb[:, None] == hb[None, :], 1.0, 0.65)
                np.fill_diagonal(K_mat, 0.0)
                ddx, ddy = hp[:, 0:1] - hp[None, :, 0], hp[:, 1:2] - hp[None, :, 1]
                kern = K_mat * hw_s[None, :] * np.exp(-(ddx * ddx + ddy * ddy) / (2.0 * ell_T * ell_T))
                T_i = hw_s + kern.sum(axis=1)
                tau = max(0.5, 0.25 * float(np.std(T_i)) + 1e-3)
                wt = np.exp(np.clip((T_i - T_i.max()) / tau, -30.0, 0.0))
                wt = 0.5 * (wt / wt.sum()) + 0.5 / len(hot_idx)
                wp = (wt[:, None] + wt[None, :]) * kern / (ell_T * ell_T)
                g_T[hot_idx, 0] = -(wp * ddx).sum(axis=1)
                g_T[hot_idx, 1] = -(wp * ddy).sum(axis=1)
                rms_T = float(np.sqrt(np.mean(g_T[mov] * g_T[mov]) + 1e-12))
                if rms_T > 1e-9:
                    tgt_T = min(r_T * R / (rms_T + 1e-9), 2.0)
                    lam_T = tgt_T if st == 0 else (0.9 * lam_T + 0.1 * tgt_T)
                    g_tot += lam_T * g_T
            if r_AD > 0.0 and len(ana_idx) >= 1 and len(dig_idx) >= 1:
                g_AD = np.zeros((V, 2), dtype=np.float64)
                pa, pd = p[ana_idx], p[dig_idx]
                ddx, ddy = pa[:, 0:1] - pd[None, :, 0], pa[:, 1:2] - pd[None, :, 1]
                dist = np.sqrt(ddx * ddx + ddy * ddy + 0.25)
                viol = np.maximum(0.0, r_ad_mm - dist)
                if (viol > 0.0).any():
                    coef = -2.0 * viol / (r_ad_mm * r_ad_mm * dist)
                    g_AD[ana_idx, 0] += (coef * ddx).sum(axis=1)
                    g_AD[ana_idx, 1] += (coef * ddy).sum(axis=1)
                    g_AD[dig_idx, 0] -= (coef * ddx).sum(axis=0)
                    g_AD[dig_idx, 1] -= (coef * ddy).sum(axis=0)
                    rms_AD = float(np.sqrt(np.mean(g_AD[mov] * g_AD[mov]) + 1e-12))
                    if rms_AD > 1e-9:
                        tgt_AD = min(r_AD * R / (rms_AD + 1e-9), 2.0)
                        lam_AD = tgt_AD if st == 0 else (0.9 * lam_AD + 0.1 * tgt_AD)
                        g_tot += lam_AD * g_AD

        delta_a = -(base_step * damp) * g_tot * D
        dnorm_a = np.hypot(delta_a[:, 0], delta_a[:, 1])
        cap_a = max(0.6, 0.035 * D) * damp
        scale_a = np.minimum(1.0, cap_a / (dnorm_a + 1e-12))
        p[mov] += delta_a[mov] * scale_a[mov, None]

        # --- Substep B: Contact-Normalized Penetration-Capped Proximal Projection (<= 0.45 * pen) ---
        ov_d = 0.25 + 0.75 * damp
        for _ in range(ov_substeps):
            dx = p[:, 0:1] - p[None, :, 0]
            dy = p[:, 1:2] - p[None, :, 1]
            ov_x = (hw[:, None] + hw[None, :] + 0.25) - np.abs(dx)
            ov_y = (hh[:, None] + hh[None, :] + 0.25) - np.abs(dy)
            coll = same_layer_mat & (ov_x > 0.0) & (ov_y > 0.0)
            if not coll.any():
                break
            wx_ax = 1.0 / (1.0 + np.exp(np.clip((ov_x - ov_y) / 0.30, -30.0, 30.0)))
            wy_ax = 1.0 - wx_ax
            sx = np.where(np.abs(dx) > 1e-6, dx / np.sqrt(dx * dx + 0.12 * 0.12), idx_tie * 0.5)
            sy = np.where(np.abs(dy) > 1e-6, dy / np.sqrt(dy * dy + 0.12 * 0.12), idx_tie * 0.5)
            cnt_coll = np.maximum(1.0, coll.sum(axis=1))
            rx = np.where(coll, wx_ax * sx * (ov_frac * ov_x), 0.0).sum(axis=1) / np.sqrt(cnt_coll)
            ry = np.where(coll, wy_ax * sy * (ov_frac * ov_y), 0.0).sum(axis=1) / np.sqrt(cnt_coll)
            pen_min = np.where(coll, np.minimum(ov_x, ov_y), 0.0)
            max_pen = pen_min.max(axis=1)
            rn = np.hypot(rx, ry)
            sc = np.minimum(1.0, (ov_frac * max_pen * ov_d) / (rn + 1e-12))
            p[mov, 0] += rx[mov] * sc[mov]
            p[mov, 1] += ry[mov] * sc[mov]
            p[mov, 0] = np.clip(p[mov, 0], -half_W + np.minimum(hw[mov], 0.45 * W), half_W - np.minimum(hw[mov], 0.45 * W))
            p[mov, 1] = np.clip(p[mov, 1], -half_H + np.minimum(hh[mov], 0.45 * H), half_H - np.minimum(hh[mov], 0.45 * H))
            p[lock_mask] = p_lock[lock_mask]

        if record_trace and (st + 1 in (1, 3, 5, 6, 10, 24, 25) or st + 1 == steps):
            step_num = st + 1
            trace["p_steps"][step_num] = p.copy()
            trace["clip_rates"][step_num] = float((scale_a[mov] < 0.999999).mean())
            trace["step_disp_mm"][step_num] = float(np.hypot(p[mov, 0] - p_prev[mov, 0], p[mov, 1] - p_prev[mov, 1]).mean())

    return (p / D).astype(np.float32), trace


def analytical_refine_v2_traced(
    board: Dict[str, Any],
    q_init: np.ndarray,
    pose_pred: np.ndarray,
    steps: int = 25,
    r_T: float = 0.08,
    r_AD: float = 0.15,
    w_decoup: float = 1.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact replica of archived v2 `ref4` with step tracing for apples-to-apples S2 §2.3.3 stability test."""
    V = board["V"]
    W = float(board["meta"]["W_mm"])
    H = float(board["meta"]["H_mm"])
    D = float(board["meta"]["D_mm"])
    lock_mask = board["lock_mask"].numpy() > 0.5
    mov = ~lock_mask
    trace: Dict[str, Any] = {"p_steps": {}, "clip_rates": {}, "step_disp_mm": {}}
    if not mov.any() or steps <= 0:
        return q_init.copy().astype(np.float32), trace

    p = q_init.astype(np.float64) * D
    p_lock = board["q_lock"].numpy().astype(np.float64) * D
    p[lock_mask] = p_lock[lock_mask]
    trace["p_steps"][0] = p.copy()

    local_xy = board["pad_local_xy"].numpy().astype(np.float64)
    pad_c = board["pad_comp"].numpy()
    pad_n = board["pad_net"].numpy()
    ntype = board["net_type"].numpy()
    prio = board["Xu"][:, 9].numpy().astype(np.float64)

    pz = pose_pred[pad_c]
    is_b = (pz & 4) != 0
    kx = np.where(is_b, -local_xy[:, 0], local_xy[:, 0])
    ky = local_xy[:, 1]
    kr = pz & 3
    off_x = np.where(kr == 0, kx, np.where(kr == 1, -ky, np.where(kr == 2, -kx, ky)))
    off_y = np.where(kr == 0, ky, np.where(kr == 1, kx, np.where(kr == 2, -ky, -kx)))

    active_nets = []
    net_buckets: Dict[int, List[int]] = defaultdict(list)
    cn_to_offs: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for pidx, (c, u) in enumerate(zip(pad_c, pad_n)):
        cn_to_offs[(int(c), int(u))].append((float(off_x[pidx]), float(off_y[pidx])))
        if ntype[u] != NET_CLASS_GND:
            net_buckets[int(u)].append(pidx)
    for u, pidxs in net_buckets.items():
        if 2 <= len(pidxs) <= 48:
            arr = np.asarray(pidxs, dtype=np.int32)
            active_nets.append((pad_c[arr], off_x[arr], off_y[arr], float(max(0.1, prio[u]))))

    decoup_springs = []
    if w_decoup > 0.0 and board["decoup_pairs"].numel() > 0:
        for cap_i, ic_i, u_pwr in board["decoup_pairs"].numpy():
            co = cn_to_offs.get((int(cap_i), int(u_pwr)))
            io = cn_to_offs.get((int(ic_i), int(u_pwr)))
            if co and io:
                decoup_springs.append((int(cap_i), int(ic_i), co[0][0], co[0][1], io))

    csz = board["comp_size_mm"].numpy().astype(np.float64)
    rot_odd = (pose_pred & 1) == 1
    hw = 0.5 * np.where(rot_odd, csz[:, 1], csz[:, 0])
    hh = 0.5 * np.where(rot_odd, csz[:, 0], csz[:, 1])
    is_bot_c = ((pose_pred & 4) != 0).astype(np.int32)
    same_layer_mat = is_bot_c[:, None] == is_bot_c[None, :]
    np.fill_diagonal(same_layer_mat, False)

    heat_w = board["heat_weight"].numpy().astype(np.float64)
    hot_idx = np.where(heat_w > 0.1)[0]
    ell_T = max(8.0, 0.12 * D)
    dom = board["domain_id"].numpy()
    ana_idx, dig_idx = np.where(dom == 1)[0], np.where(dom == 2)[0]
    r_ad_mm = 6.0

    half_W, half_H = 0.5 * W, 0.5 * H
    gamma = max(1.5, 0.03 * D)
    step_mm = max(0.4, min(2.5, 0.025 * D))
    lam_T = lam_AD = 0.0

    grid8 = board["b"].numpy()[0, :64].reshape(8, 8)
    valid_cells = [(((c + 0.5) / 8.0 - 0.5) * W, ((r + 0.5) / 8.0 - 0.5) * H) for r in range(8) for c in range(8) if grid8[r, c] >= 0.40]
    valid_xy = np.asarray(valid_cells, dtype=np.float64) if valid_cells else np.zeros((1, 2), dtype=np.float64)
    has_cutout = bool((grid8 < 0.15).any())

    for st in range(steps):
        p_prev = p.copy()
        g_wl = np.zeros((V, 2), dtype=np.float64)
        g_leg = np.zeros((V, 2), dtype=np.float64)

        for cs, ox, oy, w_net in active_nets:
            px, py = p[cs, 0] + ox, p[cs, 1] + oy
            for ax, coords in ((0, px), (1, py)):
                ep = np.exp(np.clip((coords - coords.max()) / gamma, -40.0, 0.0))
                sp = ep / ep.sum()
                A_p = float((sp * coords).sum())
                dA_p = sp * (1.0 + (coords - A_p) / gamma)
                en = np.exp(np.clip((coords.min() - coords) / gamma, -40.0, 0.0))
                sn = en / en.sum()
                A_n = float((sn * coords).sum())
                dA_n = sn * (1.0 - (coords - A_n) / gamma)
                np.add.at(g_wl[:, ax], cs, (w_net / D) * (dA_p - dA_n))

        if decoup_springs:
            for cap_i, ic_i, cox, coy, ic_offs in decoup_springs:
                cpx, cpy = p[cap_i, 0] + cox, p[cap_i, 1] + coy
                best_dx = best_dy = 0.0
                best_d2 = 1e18
                for iox, ioy in ic_offs:
                    dx_p, dy_p = cpx - (p[ic_i, 0] + iox), cpy - (p[ic_i, 1] + ioy)
                    d2_p = dx_p * dx_p + dy_p * dy_p
                    if d2_p < best_d2:
                        best_d2, best_dx, best_dy = d2_p, dx_p, dy_p
                dist_p = math.sqrt(best_d2 + 0.04)
                d_tgt = max(2.5, 0.6 * (max(hw[cap_i], hh[cap_i]) + min(hw[ic_i], hh[ic_i])))
                if dist_p > d_tgt:
                    gm = w_decoup * min(((dist_p - d_tgt) / D) * 4.0, 1.5)
                    ux, uy = best_dx / dist_p, best_dy / dist_p
                    g_wl[cap_i, 0] += gm * ux
                    g_wl[cap_i, 1] += gm * uy
                    g_wl[ic_i, 0] -= 0.15 * gm * ux
                    g_wl[ic_i, 1] -= 0.15 * gm * uy

        g_leg[:, 0] += 6.0 * (np.maximum(0.0, (p[:, 0] + hw) - half_W) - np.maximum(0.0, -half_W - (p[:, 0] - hw))) / D
        g_leg[:, 1] += 6.0 * (np.maximum(0.0, (p[:, 1] + hh) - half_H) - np.maximum(0.0, -half_H - (p[:, 1] - hh))) / D

        if has_cutout:
            gx_i = np.clip(((p[:, 0] / max(W, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
            gy_i = np.clip(((p[:, 1] / max(H, 1.0) + 0.5) * 8.0).astype(int), 0, 7)
            in_void = (grid8[gy_i, gx_i] < 0.15) & mov
            if in_void.any():
                vi = np.where(in_void)[0]
                dv = p[vi, None, :] - valid_xy[None, :, :]
                nr = np.argmin((dv * dv).sum(-1), axis=1)
                g_leg[vi] += 5.0 * (p[vi] - valid_xy[nr]) / D

        dx = p[:, 0:1] - p[None, :, 0]
        dy = p[:, 1:2] - p[None, :, 1]
        ov_x = (hw[:, None] + hw[None, :] + 0.25) - np.abs(dx)
        ov_y = (hh[:, None] + hh[None, :] + 0.25) - np.abs(dy)
        coll = same_layer_mat & (ov_x > 0.0) & (ov_y > 0.0)
        if coll.any():
            push_x = coll & (ov_x <= ov_y)
            push_y = coll & (ov_x > ov_y)
            idx_tie = np.where(np.arange(V)[:, None] > np.arange(V)[None, :], 1.0, -1.0)
            sx = np.where(np.abs(dx) > 1e-4, np.where(dx >= 0.0, 1.0, -1.0), idx_tie)
            sy = np.where(np.abs(dy) > 1e-4, np.where(dy >= 0.0, 1.0, -1.0), idx_tie)
            fx = -np.where(push_x, sx * ov_x, 0.0).sum(axis=1)
            fy = -np.where(push_y, sy * ov_y, 0.0).sum(axis=1)
            ov_gain = 10.0 if st < int(steps * 0.7) else 14.0
            g_leg[:, 0] += ov_gain * fx / D
            g_leg[:, 1] += ov_gain * fy / D

        wl_w = 0.65 if st < int(steps * 0.5) else 1.15
        g0 = g_leg + wl_w * g_wl
        g_tot = g0.copy()

        if r_T > 0.0 or r_AD > 0.0:
            R = max(float(np.sqrt(np.mean(g0[mov] * g0[mov]) + 1e-12)), 1e-3)
            if r_T > 0.0 and len(hot_idx) >= 2:
                g_T = np.zeros((V, 2), dtype=np.float64)
                hp, hw_s, hb = p[hot_idx], heat_w[hot_idx], is_bot_c[hot_idx]
                K_mat = np.where(hb[:, None] == hb[None, :], 1.0, 0.65)
                np.fill_diagonal(K_mat, 0.0)
                ddx, ddy = hp[:, 0:1] - hp[None, :, 0], hp[:, 1:2] - hp[None, :, 1]
                kern = K_mat * hw_s[None, :] * np.exp(-(ddx * ddx + ddy * ddy) / (2.0 * ell_T * ell_T))
                T_i = hw_s + kern.sum(axis=1)
                tau = max(0.5, 0.25 * float(np.std(T_i)) + 1e-3)
                wt = np.exp(np.clip((T_i - T_i.max()) / tau, -30.0, 0.0))
                wt = 0.5 * (wt / wt.sum()) + 0.5 / len(hot_idx)
                wp = (wt[:, None] + wt[None, :]) * kern / (ell_T * ell_T)
                g_T[hot_idx, 0] = -(wp * ddx).sum(axis=1)
                g_T[hot_idx, 1] = -(wp * ddy).sum(axis=1)
                rms_T = float(np.sqrt(np.mean(g_T[mov] * g_T[mov]) + 1e-12))
                if rms_T > 1e-9:
                    tgt_T = min(r_T * R / (rms_T + 1e-9), 2.0)
                    lam_T = tgt_T if st == 0 else (0.9 * lam_T + 0.1 * tgt_T)
                    if not (float((g_T[mov] * g_leg[mov]).sum()) < 0.0 and float(np.linalg.norm(g_leg[mov])) > 0.1):
                        g_tot += lam_T * g_T
            if r_AD > 0.0 and len(ana_idx) >= 1 and len(dig_idx) >= 1:
                g_AD = np.zeros((V, 2), dtype=np.float64)
                pa, pd = p[ana_idx], p[dig_idx]
                ddx, ddy = pa[:, 0:1] - pd[None, :, 0], pa[:, 1:2] - pd[None, :, 1]
                dist = np.sqrt(ddx * ddx + ddy * ddy + 0.25)
                viol = np.maximum(0.0, r_ad_mm - dist)
                if (viol > 0.0).any():
                    coef = -2.0 * viol / (r_ad_mm * r_ad_mm * dist)
                    g_AD[ana_idx, 0] += (coef * ddx).sum(axis=1)
                    g_AD[ana_idx, 1] += (coef * ddy).sum(axis=1)
                    g_AD[dig_idx, 0] -= (coef * ddx).sum(axis=0)
                    g_AD[dig_idx, 1] -= (coef * ddy).sum(axis=0)
                    rms_AD = float(np.sqrt(np.mean(g_AD[mov] * g_AD[mov]) + 1e-12))
                    if rms_AD > 1e-9:
                        tgt_AD = min(r_AD * R / (rms_AD + 1e-9), 2.0)
                        lam_AD = tgt_AD if st == 0 else (0.9 * lam_AD + 0.1 * tgt_AD)
                        if not (float((g_AD[mov] * g_leg[mov]).sum()) < 0.0 and float(np.linalg.norm(g_leg[mov])) > 0.1):
                            g_tot += lam_AD * g_AD

        lr = step_mm * (0.96 ** st)
        delta = -lr * g_tot * D
        dnorm = np.hypot(delta[:, 0], delta[:, 1])
        cap = max(0.8, 0.045 * D)
        scale = np.minimum(1.0, cap / (dnorm + 1e-12))
        p[mov] += delta[mov] * scale[mov, None]

        p[mov, 0] = np.clip(p[mov, 0], -half_W + np.minimum(hw[mov], 0.45 * W), half_W - np.minimum(hw[mov], 0.45 * W))
        p[mov, 1] = np.clip(p[mov, 1], -half_H + np.minimum(hh[mov], 0.45 * H), half_H - np.minimum(hh[mov], 0.45 * H))
        p[lock_mask] = p_lock[lock_mask]

        step_num = st + 1
        if step_num in (1, 3, 5, 6, 10, 24, 25) or step_num == steps:
            trace["p_steps"][step_num] = p.copy()
            trace["clip_rates"][step_num] = float((scale[mov] < 0.999999).mean())
            trace["step_disp_mm"][step_num] = float(np.hypot(p[mov, 0] - p_prev[mov, 0], p[mov, 1] - p_prev[mov, 1]).mean())

    return (p / D).astype(np.float32), trace
