"""Phase 3 Step 3B (Colab GPU + Native Linux Rust `eda-core-cli`): Online Black-Box `LOO Flow-GRPO`.

Aligns Stage 2 `SubcircuitFlowPlacerV3` (2D OT-CFM + C_4 x Z_2 dual-clock Mask CTMC) directly
against real Rust `ROUTE3D` frozen `strict` physical rewards:
    R = (c - 0.35 * p_v - 0.10 * p_l - 0.05 * p_d) / n   (or -1.0 on any hard violation)

Strict mathematical compliance with paper6 §4.2–4.3:
  - Uses `src/flow_v3_math.py`: pre-projection SDE kernel `sde_kernel_step`, double-precision
    equal-variance `pre_projection_step_loss`, and unbiased `compute_loo_advantages`.
  - Policy log-likelihood accounted STRICTLY on pre-projection raw actions (`raw_xy`, `z_drawn`);
    terminal P0 grid-exact legalizer `C_PCB` + Rust `ROUTE3D` treated as fixed non-differentiable env kernel.
  - Dynamic KL anchor against frozen Stage 2 `model_ref` (target 0.01 nat/dim/step) + unfreezes
    only readout heads + last 3 GraphGPS layers + geometric anti-drift gate on `v2_val`.
  - Exports strictly under `--out-dir` (`artifacts/v3_phase3/subcircuit_flow_v3_grpo.onnx`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import pickle
import queue
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.bench_rust_100 import evaluate_placement_on_fixture
from src.flow_v3_math import compute_loo_advantages, pre_projection_step_loss, sde_kernel_step
from src.layout_tensors import FLOW_COND_DIM, NUM_RELATIONS_GEN, build_flow_cond_and_adj
from src.model_flow import SIGMA_XY, T_EMBED_DIM
from src.model_flow_v3 import (
    MASK_POSE_TOKEN,
    NUM_POSE_TOKENS,
    SubcircuitFlowPlacerV3,
    make_flow_v3_x0_mean_torch,
    make_ts_embedding_torch,
    zrel_to_cs_lay_np,
)
from src.rust_bridge import EdaCoreWorker
from src.train_flow_v3 import evaluate_v3_ctmc_validation, export_and_verify_v3_ctmc_onnx
from src.v3_p0_diagnostics import snap_flow_output_checked


class PersistentRustPool:
    """Thread-safe pool of persistent `eda-core-cli --serve` OS processes for blazing-fast online RL rewards."""

    def __init__(self, bin_path: Path, num_workers: int = 6) -> None:
        self.bin_path = Path(bin_path)
        self.num_workers = max(1, int(num_workers))
        self._q: queue.Queue[EdaCoreWorker] = queue.Queue()
        self._workers: List[EdaCoreWorker] = []
        self._ex = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)
        for _ in range(self.num_workers):
            w = EdaCoreWorker(self.bin_path)
            assert w.ping(), f"Rust CLI worker failed PING: {self.bin_path}"
            self._workers.append(w)
            self._q.put(w)

    def _eval_one(self, task: Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]) -> Dict[str, Any]:
        fx, spec, y5_mov, force_same_layer = task
        poses, _, leg_info = snap_flow_output_checked(
            fx,
            y5_mov,
            legalize=True,
            enforce_polarity=True,
            force_anchor_layer=force_same_layer,
            enforce_chains=True,
        )
        w = self._q.get()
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
            ev["legalize_status"] = leg_info["status"]
            return ev
        finally:
            self._q.put(w)

    def eval_batch(self, tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]]) -> List[Dict[str, Any]]:
        futs = [self._ex.submit(self._eval_one, t) for t in tasks]
        return [f.result() for f in futs]

    def close(self) -> None:
        self._ex.shutdown(wait=True)
        for w in self._workers:
            w.close()
        self._workers.clear()


def _collate_cond_group(
    fx_items: List[Dict[str, Any]],
    group_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Tile B_cond fixtures x G trajectories -> [B_cond * G, N_max, ...] tensors."""
    b_cond = len(fx_items)
    total_m = b_cond * group_size
    n_max = max(int(it["sample"]["n_total"]) for it in fx_items)

    cond_b = np.zeros((total_m, n_max, FLOW_COND_DIM), dtype=np.float32)
    adj_b = np.zeros((total_m, NUM_RELATIONS_GEN, n_max, n_max), dtype=np.float32)
    fixed_b = np.zeros((total_m, n_max, 5), dtype=np.float32)
    nm_b = np.zeros((total_m, n_max), dtype=np.float32)
    mm_b = np.zeros((total_m, n_max), dtype=np.float32)

    for bi, it in enumerate(fx_items):
        s = it["sample"]
        nt, np_mov = int(s["n_total"]), int(s["n_mov"])
        c, a = build_flow_cond_and_adj(s)
        fp = s["fixed_pose"]
        for gi in range(group_size):
            row = bi * group_size + gi
            cond_b[row, :nt] = c
            adj_b[row, :, :nt, :nt] = a
            fixed_b[row, :nt] = fp
            nm_b[row, :nt] = 1.0
            mm_b[row, 1 : 1 + np_mov] = 1.0

    return {
        "cond": torch.from_numpy(cond_b).to(device),
        "adj": torch.from_numpy(adj_b).to(device),
        "fixed_pose": torch.from_numpy(fixed_b).to(device),
        "node_mask": torch.from_numpy(nm_b).to(device),
        "mov_mask": torch.from_numpy(mm_b).to(device),
    }


@torch.no_grad()
def collect_online_grpo_rollout(
    model_old: SubcircuitFlowPlacerV3,
    model_ref: SubcircuitFlowPlacerV3,
    fx_items: List[Dict[str, Any]],
    rust_pool: PersistentRustPool,
    device: torch.device,
    group_size: int = 8,
    k_steps: int = 10,
    unmask_steps: int = 7,
    sde_amp: float = 0.35,
    init_temp_xy: float = 0.65,
    temp_z: float = 0.90,
) -> Dict[str, Any]:
    """Roll out G trajectories per fixture under frozen `model_old`, cache pre-projection actions,
    and score terminal legalized layouts with real black-box Rust `ROUTE3D` (frozen `strict` mode)."""
    model_old.eval()
    model_ref.eval()

    b_cond = len(fx_items)
    total_m = b_cond * group_size
    batch = _collate_cond_group(fx_items, group_size, device)
    cond = batch["cond"]
    adj = batch["adj"]
    fixed_p = batch["fixed_pose"]
    nm = batch["node_mask"]
    mm = batch["mov_mask"]
    mm_e = mm.unsqueeze(-1)
    n_max = cond.shape[1]

    mu_0 = make_flow_v3_x0_mean_torch(cond)  # [M, N, 2]
    scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)

    xy = (mu_0 + float(init_temp_xy) * SIGMA_XY * torch.randn_like(mu_0)) * mm_e
    z_cur = torch.full((total_m, n_max), MASK_POSE_TOKEN, device=device, dtype=torch.long)
    h = 1.0 / float(k_steps)

    step_records: List[Dict[str, Any]] = []
    for k in range(k_steps):
        t_k = k / float(k_steps)
        s_k = min(1.0, k / float(unmask_steps))
        s_next = min(1.0, (k + 1) / float(unmask_steps))

        z_oh = F.one_hot(z_cur, num_classes=9).float() * mm_e
        t_t = torch.full((total_m, 1), t_k, device=device, dtype=torch.float32)
        s_t = torch.full((total_m, 1), s_k, device=device, dtype=torch.float32)
        ts_emb = make_ts_embedding_torch(t_t, s_t, T_EMBED_DIM)

        v_old, z_logits_old = model_old.forward_batch(cond, fixed_p, xy, z_oh, ts_emb, adj, node_mask=nm)
        v_ref, z_logits_ref = model_ref.forward_batch(cond, fixed_p, xy, z_oh, ts_emb, adj, node_mask=nm)

        # Continuous 2D pre-projection Gaussian SDE action (paper6 §4.2-4.3)
        mu_old, d_var = sde_kernel_step(xy, v_old, mu_0, scale_xy, s=t_k, h=h, amp=sde_amp)
        mu_ref, _ = sde_kernel_step(xy, v_ref, mu_0, scale_xy, s=t_k, h=h, amp=sde_amp)
        raw_xy = (mu_old + torch.sqrt(d_var) * torch.randn_like(mu_old)) * mm_e

        # Discrete C_4 x Z_2 unmasking action
        rev_mask = torch.zeros((total_m, n_max), device=device, dtype=torch.bool)
        c_drawn = torch.zeros((total_m, n_max), device=device, dtype=torch.long)
        logp_z_old = torch.zeros((total_m, n_max), device=device, dtype=torch.float32)
        logp_z_ref_full = F.log_softmax(z_logits_ref.float() / float(temp_z), dim=-1)

        if s_k < 1.0:
            p_rev = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
            is_hid = (z_cur == MASK_POSE_TOKEN) & (mm > 0.5)
            rev_mask = is_hid if s_next >= 1.0 - 1e-9 else (is_hid & (torch.rand((total_m, n_max), device=device) < p_rev))
            if bool(rev_mask.any().item()):
                logp_old_full = F.log_softmax(z_logits_old.float() / float(temp_z), dim=-1)
                probs_old = logp_old_full.exp().clamp_min(1e-8)
                probs_old = probs_old / probs_old.sum(dim=-1, keepdim=True)
                flat_draw = torch.multinomial(probs_old.reshape(-1, NUM_POSE_TOKENS), 1).reshape(total_m, n_max)
                c_drawn = flat_draw
                logp_z_old = logp_old_full.gather(-1, c_drawn.unsqueeze(-1)).squeeze(-1)
                z_next = torch.where(rev_mask, c_drawn, z_cur)
            else:
                z_next = z_cur
        else:
            z_next = z_cur

        step_records.append(
            {
                "t_k": t_k,
                "s_k": s_k,
                "xy_k": xy.detach().cpu(),
                "z_k": z_cur.detach().cpu(),
                "raw_xy": raw_xy.detach().cpu(),
                "mu_old": mu_old.detach().cpu(),
                "mu_ref": mu_ref.detach().cpu(),
                "d_var": d_var.detach().cpu(),
                "rev_mask": rev_mask.detach().cpu(),
                "c_drawn": c_drawn.detach().cpu(),
                "logp_z_old": logp_z_old.detach().cpu(),
                "logp_z_ref_full": logp_z_ref_full.detach().cpu(),
            }
        )
        xy = raw_xy
        z_cur = z_next

    # Terminal environment kernel: P0 grid-exact C_PCB + parallel real Rust ROUTE3D (strict mode!)
    # Match deployment 75% same-layer / 25% free-layer portfolio per condition group so LOO stays unbiased
    # and the continuous 2D + C_4 heads learn genuine same-layer uncrossing!
    xy_np = xy.cpu().numpy()
    z_np = z_cur.cpu().numpy()
    tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]] = []
    for bi, it in enumerate(fx_items):
        fx = it["fx"]
        spec = it["strict_spec"]
        n_mov = int(it["sample"]["n_mov"])
        force_same = bool(it.get("_rollout_force_same_layer", True))
        for gi in range(group_size):
            row = bi * group_size + gi
            z_row = np.clip(z_np[row, 1 : 1 + n_mov], 0, 7)
            c_r, s_r, l_r = zrel_to_cs_lay_np(z_row)
            y5 = np.stack([xy_np[row, 1 : 1 + n_mov, 0], xy_np[row, 1 : 1 + n_mov, 1], c_r, s_r, l_r], axis=-1).astype(np.float32)
            tasks.append((fx, spec, y5, force_same))

    evals = rust_pool.eval_batch(tasks)
    rewards = torch.tensor([float(e["reward_strict"]) for e in evals], dtype=torch.float32).reshape(b_cond, group_size)
    adv_mat = compute_loo_advantages(rewards)
    # Zero out flat groups where all G candidates had identical reward
    row_std = rewards.std(dim=1, unbiased=False, keepdim=True)
    adv_mat = torch.where(row_std < 1e-6, torch.zeros_like(adv_mat), adv_mat)

    return {
        "batch_cpu": {k: v.cpu() for k, v in batch.items()},
        "mu_0_cpu": mu_0.cpu(),
        "step_records": step_records,
        "rewards": rewards,
        "advantages": adv_mat,
        "evals": evals,
    }


@torch.no_grad()
def evaluate_grpo_val_rust(
    model: SubcircuitFlowPlacerV3,
    val_fx_items: List[Dict[str, Any]],
    rust_pool: PersistentRustPool,
    device: torch.device,
    k_eval: int = 4,
    k_steps: int = 16,
    unmask_steps: int = 12,
    seed: int = 999,
) -> Dict[str, Any]:
    """Evaluate policy on held-out `val` fixtures via real Rust `ROUTE3D` (frozen `strict` mode)."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    h = 1.0 / float(k_steps)

    tasks: List[Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, bool]] = []
    temps = torch.tensor([0.0, 0.35, 0.65, 0.90][:k_eval], device=device, dtype=torch.float32)

    for it in val_fx_items:
        s = it["sample"]
        nt, n_mov = int(s["n_total"]), int(s["n_mov"])
        c, a = build_flow_cond_and_adj(s)
        cond_b = torch.from_numpy(np.broadcast_to(c[None], (k_eval, nt, FLOW_COND_DIM)).copy()).to(device)
        adj_b = torch.from_numpy(np.broadcast_to(a[None], (k_eval, NUM_RELATIONS_GEN, nt, nt)).copy()).to(device)
        fp_b = torch.from_numpy(np.broadcast_to(s["fixed_pose"][None], (k_eval, nt, 5)).copy()).to(device)
        nm_b = torch.ones((k_eval, nt), device=device)
        mm_b = torch.zeros((k_eval, nt), device=device)
        mm_b[:, 1 : 1 + n_mov] = 1.0
        mm_e = mm_b.unsqueeze(-1)

        mu_0 = make_flow_v3_x0_mean_torch(cond_b)
        eps = torch.randn(mu_0.shape, device=device, generator=gen)
        xy = (mu_0 + temps.view(k_eval, 1, 1) * SIGMA_XY * eps) * mm_e
        z_cur = torch.full((k_eval, nt), MASK_POSE_TOKEN, device=device, dtype=torch.long)

        for step in range(k_steps):
            t_k = step / float(k_steps)
            s_k = min(1.0, step / float(unmask_steps))
            s_next = min(1.0, (step + 1) / float(unmask_steps))
            z_oh = F.one_hot(z_cur, num_classes=9).float() * mm_e
            ts_emb = make_ts_embedding_torch(
                torch.full((k_eval, 1), t_k, device=device),
                torch.full((k_eval, 1), s_k, device=device),
                T_EMBED_DIM,
            )
            v_xy, z_logits = model.forward_batch(cond_b, fp_b, xy, z_oh, ts_emb, adj_b, node_mask=nm_b)
            if s_k < 1.0:
                p_rev = 1.0 if s_next >= 1.0 - 1e-9 else (s_next - s_k) / max(1e-6, 1.0 - s_k)
                is_hid = (z_cur == MASK_POSE_TOKEN) & (mm_b > 0.5)
                u_d = torch.rand((k_eval, nt), device=device, generator=gen)
                rev = is_hid if s_next >= 1.0 - 1e-9 else (is_hid & (u_d < p_rev))
                z_map = z_logits.argmax(dim=-1)
                z_cur = torch.where(rev, z_map, z_cur)
            xy = (xy + h * v_xy) * mm_e

        xy_np = xy.cpu().numpy()
        z_np = z_cur.cpu().numpy()
        for ki in range(k_eval):
            z_row = np.clip(z_np[ki, 1 : 1 + n_mov], 0, 7)
            cr, sr, lr = zrel_to_cs_lay_np(z_row)
            y5 = np.stack([xy_np[ki, 1 : 1 + n_mov, 0], xy_np[ki, 1 : 1 + n_mov, 1], cr, sr, lr], axis=-1).astype(np.float32)
            # First 3/4 same-layer quota matching deployment portfolio, last 1/4 policy-native layer
            tasks.append((it["fx"], it["strict_spec"], y5, (ki < max(1, (k_eval * 3) // 4))))

    evals = rust_pool.eval_batch(tasks)
    k1_evals = evals[0::k_eval]
    orc_evals = [
        max(evals[i * k_eval : (i + 1) * k_eval], key=lambda e: (e["reward_strict"], e["resolved_conns"], -e["num_vias"]))
        for i in range(len(val_fx_items))
    ]
    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, float]:
        tot_c = sum(r["total_conns"] for r in rows)
        res_c = sum(r["resolved_conns"] for r in rows)
        return {
            "copper_micro": round(res_c / max(1, tot_c), 4),
            "mean_vias": round(float(np.mean([r["num_vias"] for r in rows])), 3),
            "mean_wire_mm": round(float(np.mean([r["wirelength_mm"] for r in rows])), 2),
            "mean_reward_strict": round(float(np.mean([r["reward_strict"] for r in rows])), 4),
            "zero_col300_rate": round(float(np.mean([1.0 if r["zero_collision_300um"] else 0.0 for r in rows])), 4),
        }

    return {
        "k1": _agg(k1_evals),
        "mean_all": _agg(evals),
        "oracle_k": _agg(orc_evals),
    }


def configure_grpo_trainable_params(model: SubcircuitFlowPlacerV3, unfreeze_last_layers: int = 3) -> List[torch.nn.Parameter]:
    """Freeze lower encoder/blocks; unfreeze readout heads + last `unfreeze_last_layers` GraphGPS blocks (paper6 §4.3)."""
    for p in model.parameters():
        p.requires_grad = False
    trainable_prefixes = ("vel_", "pose_")
    for name, p in model.named_parameters():
        if name.startswith(trainable_prefixes):
            p.requires_grad = True
    n_l = len(model.layers)
    for idx in range(max(0, n_l - unfreeze_last_layers), n_l):
        for p in model.layers[idx].parameters():
            p.requires_grad = True
        for p in model.layer_ts_projs[idx].parameters():
            p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def main() -> None:
    parser = argparse.ArgumentParser(description="Online Black-Box Rust ROUTE3D LOO Flow-GRPO for SubcircuitFlowPlacerV3.")
    parser.add_argument("--init-ckpt", type=str, required=True, help="Stage 2 best_flow_v3_ctmc.pt")
    parser.add_argument("--grpo-dir", type=str, required=True, help="Dir containing v3_grpo_fixtures_{train,val}.pkl")
    parser.add_argument("--data-dir", type=str, required=True, help="Dir containing v3_layout_{val,test}.pkl for anti-drift check")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--eda-cli", type=str, required=True, help="Path to native eda-core-cli binary")
    parser.add_argument("--rust-workers", type=int, default=6)
    parser.add_argument("--outer-steps", type=int, default=42)
    parser.add_argument("--conds-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--k-steps", type=int, default=10)
    parser.add_argument("--unmask-steps", type=int, default=7)
    parser.add_argument("--sde-amp", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--beta-xy", type=float, default=0.02)
    parser.add_argument("--beta-z", type=float, default=0.04)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--val-fx-cap", type=int, default=40)
    parser.add_argument("--max-wall-sec", type=float, default=2700.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_dir = Path(args.grpo_dir)
    data_dir = Path(args.data_dir)

    with (grpo_dir / "v3_grpo_fixtures_train.pkl").open("rb") as f:
        train_fxs = pickle.load(f)
    with (grpo_dir / "v3_grpo_fixtures_val.pkl").open("rb") as f:
        val_fxs = pickle.load(f)[: args.val_fx_cap]
    with (data_dir / "v3_layout_val.pkl").open("rb") as f:
        val_layout = pickle.load(f)[:300]
    with (data_dir / "v3_layout_test.pkl").open("rb") as f:
        test_layout = pickle.load(f)

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    model = SubcircuitFlowPlacerV3(
        cond_dim=ckpt.get("cond_dim", FLOW_COND_DIM),
        hidden_dim=ckpt.get("hidden_dim", 128),
        num_layers=ckpt.get("num_layers", 7),
        dropout=0.0,  # Zero dropout during RL per paper6 §4.2
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])

    model_ref = copy.deepcopy(model).to(device)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad = False

    trainable_params = configure_grpo_trainable_params(model, unfreeze_last_layers=3)
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    n_rw = max(1, min(args.rust_workers, (os.cpu_count() or 4)))
    print(
        f"[Flow-GRPO] Online Black-Box Rust ROUTE3D | device={device} rust_workers={n_rw} "
        f"train_fxs={len(train_fxs)} val_fxs={len(val_fxs)} outer_steps={args.outer_steps} "
        f"B={args.conds_per_step}xG={args.group_size} trainable_params={sum(p.numel() for p in trainable_params):,}",
        flush=True,
    )

    rust_pool = PersistentRustPool(Path(args.eda_cli), num_workers=n_rw)
    t0 = time.perf_counter()
    ckpt_path = out_dir / "best_flow_v3_grpo.pt"

    try:
        # Step 0 baseline validation (frozen Stage 2 ref)
        val0_rust = evaluate_grpo_val_rust(model, val_fxs, rust_pool, device, k_eval=4)
        val0_geom = evaluate_v3_ctmc_validation(model, val_layout, device, steps=16, temp_xy=0.15)
        ref_med_err = float(val0_geom["median_centroid_err_mm"])
        best_val_score = (
            float(val0_rust["mean_all"]["mean_reward_strict"])
            + 0.5 * float(val0_rust["k1"]["mean_reward_strict"])
            + 0.5 * float(val0_rust["oracle_k"]["mean_reward_strict"])
        )
        # Save step-0 ref as fallback baseline
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_type": "SubcircuitFlowPlacerV3",
                "cond_dim": ckpt.get("cond_dim", FLOW_COND_DIM),
                "hidden_dim": ckpt.get("hidden_dim", 128),
                "num_layers": ckpt.get("num_layers", 7),
                "grpo_step": 0,
                "val_rust": val0_rust,
                "val_geom": val0_geom,
            },
            ckpt_path,
        )
        print(
            f"  [GRPO Step  0/{args.outer_steps} REF] "
            f"val_K1: Cu={100*val0_rust['k1']['copper_micro']:.2f}% vias={val0_rust['k1']['mean_vias']:.2f} R={val0_rust['k1']['mean_reward_strict']:+.4f} | "
            f"val_All: Cu={100*val0_rust['mean_all']['copper_micro']:.2f}% vias={val0_rust['mean_all']['mean_vias']:.2f} R={val0_rust['mean_all']['mean_reward_strict']:+.4f} | "
            f"geom_med={ref_med_err:.3f}mm lay={100*val0_geom['layer_acc']:.1f}%",
            flush=True,
        )

        beta_xy = float(args.beta_xy)
        beta_z = float(args.beta_z)
        low_kl_streak = 0
        rollbacks = 0
        scale_xy = torch.tensor([SIGMA_XY, SIGMA_XY], device=device, dtype=torch.float32)
        h = 1.0 / float(args.k_steps)
        temp_z = 0.90
        history: List[Dict[str, Any]] = []

        # Prioritize conditions with nontrivial routing difficulty (mix 50% uniform + 50% harder/larger boards)
        fx_weights = np.array([1.0 + 0.15 * len(it["fx"]["parts"]) for it in train_fxs], dtype=np.float64)
        fx_probs = 0.5 * (np.ones(len(train_fxs)) / len(train_fxs)) + 0.5 * (fx_weights / fx_weights.sum())

        for step in range(1, args.outer_steps + 1):
            if args.max_wall_sec > 0 and (time.perf_counter() - t0) >= args.max_wall_sec:
                print(f"  [GRPO] Reached max_wall_sec={args.max_wall_sec:.0f}s at step {step}; stopping cleanly.", flush=True)
                break
            ts = time.perf_counter()
            chosen_idxs = rng.choice(len(train_fxs), size=min(args.conds_per_step, len(train_fxs)), replace=False, p=fx_probs)
            chosen_fxs = []
            for ci, idx_i in enumerate(chosen_idxs):
                item_copy = dict(train_fxs[int(idx_i)])
                # 75% same-layer quota (matches deployment 6/8), 25% free-layer for discrete Z_2 learning
                item_copy["_rollout_force_same_layer"] = bool((step + ci) % 4 != 0)
                chosen_fxs.append(item_copy)

            model_old = copy.deepcopy(model).to(device)
            model_old.eval()
            for p in model_old.parameters():
                p.requires_grad = False

            roll = collect_online_grpo_rollout(
                model_old=model_old,
                model_ref=model_ref,
                fx_items=chosen_fxs,
                rust_pool=rust_pool,
                device=device,
                group_size=args.group_size,
                k_steps=args.k_steps,
                unmask_steps=args.unmask_steps,
                sde_amp=args.sde_amp,
                init_temp_xy=0.65,
                temp_z=temp_z,
            )

            rewards_np = roll["rewards"].numpy()
            adv_all = roll["advantages"].reshape(-1)  # [B_cond * G]
            evals = roll["evals"]
            roll_cu = sum(e["resolved_conns"] for e in evals) / max(1, sum(e["total_conns"] for e in evals))
            roll_vias = float(np.mean([e["num_vias"] for e in evals]))
            roll_r = float(rewards_np.mean())
            roll_r_std = float(rewards_np.std(axis=1).mean())

            # Skip update if all groups in batch had zero variance
            if float(adv_all.abs().max().item()) < 1e-6:
                print(f"  [GRPO Step {step:2d}/{args.outer_steps}] flat reward batch (R={roll_r:+.4f}); skipping", flush=True)
                continue

            # Save rollback snapshot in case PPO log-ratio spikes
            snap_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # Split B_cond into 2 sequential mini-updates (paper6 §4.3: 2nd mini-batch has nontrivial PPO ratio)
            b_cond = len(chosen_fxs)
            half_c = max(1, b_cond // 2)
            mini_slices = [(0, half_c * args.group_size)]
            if half_c < b_cond:
                mini_slices.append((half_c * args.group_size, b_cond * args.group_size))

            kl_xy_vals: List[float] = []
            kl_z_vals: List[float] = []
            rolled_back = False

            # Keep dropout OFF during policy replay while enabling gradients (paper6 §4.2)
            model.eval()
            for sl_a, sl_b in mini_slices:
                opt.zero_grad(set_to_none=True)
                cond_m = roll["batch_cpu"]["cond"][sl_a:sl_b].to(device)
                adj_m = roll["batch_cpu"]["adj"][sl_a:sl_b].to(device)
                fp_m = roll["batch_cpu"]["fixed_pose"][sl_a:sl_b].to(device)
                nm_m = roll["batch_cpu"]["node_mask"][sl_a:sl_b].to(device)
                mm_m = roll["batch_cpu"]["mov_mask"][sl_a:sl_b].to(device)
                mm_e = mm_m.unsqueeze(-1)
                mu0_m = roll["mu_0_cpu"][sl_a:sl_b].to(device)
                adv_m = adv_all[sl_a:sl_b].to(device)
                m_cnt = sl_b - sl_a

                try:
                    for sr in roll["step_records"]:
                        t_k, s_k = sr["t_k"], sr["s_k"]
                        xy_k = sr["xy_k"][sl_a:sl_b].to(device)
                        z_k = sr["z_k"][sl_a:sl_b].to(device)
                        raw_xy = sr["raw_xy"][sl_a:sl_b].to(device)
                        mu_old = sr["mu_old"][sl_a:sl_b].to(device)
                        mu_ref = sr["mu_ref"][sl_a:sl_b].to(device)
                        d_var = sr["d_var"].to(device)

                        z_oh = F.one_hot(z_k, num_classes=9).float() * mm_e
                        ts_emb = make_ts_embedding_torch(
                            torch.full((m_cnt, 1), t_k, device=device),
                            torch.full((m_cnt, 1), s_k, device=device),
                            T_EMBED_DIM,
                        )
                        v_th, z_logits_th = model.forward_batch(cond_m, fp_m, xy_k, z_oh, ts_emb, adj_m, node_mask=nm_m)
                        mu_th, _ = sde_kernel_step(xy_k, v_th, mu0_m, scale_xy, s=t_k, h=h, amp=args.sde_amp)

                        # Exact pre-projection double-precision equal-variance xy GRPO step loss (src/flow_v3_math.py)
                        loss_xy, kl_xy_d, _ = pre_projection_step_loss(
                            mu_th, d_var, raw_xy, mu_old, mu_ref, mm_m > 0.5, adv_m, beta=beta_xy, clip_eps=0.10
                        )
                        kl_xy_vals.append(float(kl_xy_d.item()))

                        # Exact discrete C_4 x Z_2 categorical unmasking GRPO loss on newly revealed tokens
                        rev_m = sr["rev_mask"][sl_a:sl_b].to(device)
                        if bool(rev_m.any().item()):
                            c_dr = sr["c_drawn"][sl_a:sl_b].to(device)
                            lp_old = sr["logp_z_old"][sl_a:sl_b].to(device)
                            lp_ref_full = sr["logp_z_ref_full"][sl_a:sl_b].to(device)
                            lp_th_full = F.log_softmax(z_logits_th.float() / temp_z, dim=-1)
                            lp_th = lp_th_full.gather(-1, c_dr.unsqueeze(-1)).squeeze(-1)

                            rev_f = rev_m.float()
                            lr_z = ((lp_th.double() - lp_old.double()) * rev_f.double()).sum(dim=-1)
                            if not lr_z.isfinite().all() or float(lr_z.abs().max().item()) > 15.0:
                                raise RuntimeError(f"Unstable discrete log-ratio: {float(lr_z.abs().max().item()):.2f}")
                            ratio_z = lr_z.exp().float()
                            pg_z = torch.minimum(ratio_z * adv_m, ratio_z.clamp(0.9, 1.1) * adv_m)
                            # Discrete KL(p_ref || p_theta) averaged per revealed token
                            p_ref = lp_ref_full.exp()
                            kl_tok = (p_ref * (lp_ref_full - lp_th_full)).sum(dim=-1)
                            kl_z_mean = (kl_tok * rev_f).sum(dim=-1) / rev_f.sum(dim=-1).clamp_min(1.0)
                            has_rev = (rev_f.sum(dim=-1) > 0.5).float()
                            loss_z = ((-pg_z + beta_z * kl_z_mean) * has_rev).sum() / has_rev.sum().clamp_min(1.0)
                            kl_z_vals.append(float((kl_z_mean * has_rev).sum().item() / max(1.0, float(has_rev.sum().item()))))
                        else:
                            loss_z = torch.zeros((), device=device)

                        ((loss_xy + 0.50 * loss_z) / float(args.k_steps)).backward()

                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
                except RuntimeError as exc:
                    print(f"  [GRPO Step {step:2d}] ROLLBACK triggered: {exc}", flush=True)
                    model.load_state_dict({k: v.to(device) for k, v in snap_state.items()})
                    rollbacks += 1
                    rolled_back = True
                    beta_xy = min(1.0, beta_xy * 2.0)
                    beta_z = min(1.0, beta_z * 2.0)
                    break

            mean_kl_xy = float(np.mean(kl_xy_vals)) if kl_xy_vals else 0.0
            mean_kl_z = float(np.mean(kl_z_vals)) if kl_z_vals else 0.0

            # Dynamic KL control (paper6 §4.3: target 0.01 nat/dim/step)
            if not rolled_back:
                if mean_kl_xy > 0.015:
                    beta_xy = min(1.0, beta_xy * 2.0)
                    low_kl_streak = 0
                elif mean_kl_xy < 0.005:
                    low_kl_streak += 1
                    if low_kl_streak >= 5:
                        beta_xy = max(0.002, beta_xy * 0.5)
                        low_kl_streak = 0
                else:
                    low_kl_streak = 0
                if mean_kl_z > 0.08:
                    beta_z = min(1.0, beta_z * 1.5)
                elif mean_kl_z < 0.01:
                    beta_z = max(0.005, beta_z * 0.85)

            history.append(
                {
                    "step": step,
                    "roll_cu": round(roll_cu, 4),
                    "roll_vias": round(roll_vias, 3),
                    "roll_r": round(roll_r, 4),
                    "roll_r_std": round(roll_r_std, 4),
                    "kl_xy": round(mean_kl_xy, 5),
                    "kl_z": round(mean_kl_z, 5),
                    "beta_xy": round(beta_xy, 5),
                    "rolled_back": rolled_back,
                }
            )

            print(
                f"  [GRPO Step {step:2d}/{args.outer_steps}] ({time.perf_counter()-ts:.1f}s) "
                f"roll_Cu={100*roll_cu:.1f}% vias={roll_vias:.2f} R={roll_r:+.4f} (std={roll_r_std:.4f}) "
                f"kl_xy={mean_kl_xy:.4f} kl_z={mean_kl_z:.4f} beta={beta_xy:.4f}",
                flush=True,
            )

            if step % args.eval_every == 0 or step == args.outer_steps:
                vr = evaluate_grpo_val_rust(model, val_fxs, rust_pool, device, k_eval=4)
                vg = evaluate_v3_ctmc_validation(model, val_layout, device, steps=16, temp_xy=0.15)
                geom_ok = (vg["median_centroid_err_mm"] <= ref_med_err + 0.45) and (vg["layer_acc"] >= 0.85)
                val_score = (
                    float(vr["mean_all"]["mean_reward_strict"])
                    + 0.5 * float(vr["k1"]["mean_reward_strict"])
                    + 0.5 * float(vr["oracle_k"]["mean_reward_strict"])
                )
                saved = ""
                if geom_ok and val_score > best_val_score:
                    best_val_score = val_score
                    saved = " *BEST*"
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "model_type": "SubcircuitFlowPlacerV3",
                            "cond_dim": ckpt.get("cond_dim", FLOW_COND_DIM),
                            "hidden_dim": ckpt.get("hidden_dim", 128),
                            "num_layers": ckpt.get("num_layers", 7),
                            "grpo_step": step,
                            "val_rust": vr,
                            "val_geom": vg,
                        },
                        ckpt_path,
                    )
                print(
                    f"    [GRPO VAL Step {step:2d}] "
                    f"K1: Cu={100*vr['k1']['copper_micro']:.2f}% vias={vr['k1']['mean_vias']:.2f} R={vr['k1']['mean_reward_strict']:+.4f} | "
                    f"All: Cu={100*vr['mean_all']['copper_micro']:.2f}% vias={vr['mean_all']['mean_vias']:.2f} R={vr['mean_all']['mean_reward_strict']:+.4f} | "
                    f"geom_med={vg['median_centroid_err_mm']:.3f}mm lay={100*vg['layer_acc']:.1f}% ok={geom_ok}{saved}",
                    flush=True,
                )

        # Export best GRPO checkpoint + verify Opset-17 ONNX & v2_test geometry fidelity
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        best_model = SubcircuitFlowPlacerV3(
            cond_dim=best_ckpt["cond_dim"],
            hidden_dim=best_ckpt["hidden_dim"],
            num_layers=best_ckpt["num_layers"],
            dropout=0.0,
        )
        best_model.load_state_dict(best_ckpt["state_dict"])
        best_model.to(device)

        test_geom = evaluate_v3_ctmc_validation(best_model, test_layout, device, steps=16, temp_xy=0.15)
        ref_test_geom = evaluate_v3_ctmc_validation(model_ref, test_layout, device, steps=16, temp_xy=0.15)
        onnx_info = export_and_verify_v3_ctmc_onnx(best_model, test_layout, out_dir / "subcircuit_flow_v3_grpo.onnx")

        summary = {
            "mode": "online_blackbox_rust_route3d_loo_flow_grpo",
            "backbone": "SubcircuitFlowPlacerV3 (2D + C4xZ2 Mask CTMC)",
            "train_elapsed_sec": round(time.perf_counter() - t0, 1),
            "outer_steps": args.outer_steps,
            "total_online_routed_trajectories": args.outer_steps * args.conds_per_step * args.group_size,
            "best_grpo_step": int(best_ckpt["grpo_step"]),
            "rollbacks": rollbacks,
            "val_rust_ref": val0_rust,
            "val_rust_best": best_ckpt["val_rust"],
            "test_geom_ref": ref_test_geom,
            "test_geom_grpo": test_geom,
            "onnx_verification": onnx_info,
            "history": history,
        }
        (out_dir / "flow_v3_grpo_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[Flow-GRPO DONE in {summary['train_elapsed_sec']}s] best_step={summary['best_grpo_step']} "
            f"val_R: {val0_rust['mean_all']['mean_reward_strict']:+.4f} -> {best_ckpt['val_rust']['mean_all']['mean_reward_strict']:+.4f} "
            f"val_vias: {val0_rust['mean_all']['mean_vias']:.2f} -> {best_ckpt['val_rust']['mean_all']['mean_vias']:.2f} | "
            f"test_med: {ref_test_geom['median_centroid_err_mm']:.3f} -> {test_geom['median_centroid_err_mm']:.3f}mm | "
            f"ONNX={onnx_info['size_mb']}MB diff={onnx_info['max_abs_diff_all']:.2e} unsafe={onnx_info['non_safe_ops']}",
            flush=True,
        )
    finally:
        rust_pool.close()


if __name__ == "__main__":
    main()
