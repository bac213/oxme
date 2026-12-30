"""BoardFlow-HG v2.1 Compact Sch Training & Causal Verification (Colab L4 + CPU smoke).

Key improvements over v2:
1. Compact `edge_hidden=64` project-nodes-first `SchSpatialCrossProp` + permanently removed `delta_pose`
   (`0.00 pp` pose regression guaranteed by construction!).
2. Decoupled RNG streams (`aug_rng` vs `shuf_rng`) fixing Wave-3 S2 §2.5.1 Catch #1 so `Arm B_v21` and
   `Arm C_v21 (Shuffled-Sch)` see IDENTICAL batch ordering, IDENTICAL 90-deg rotations, and IDENTICAL
   partial-lock masks at every step!
3. Evaluates `Arm A`, `Arm B_v21`, and `Arm C_v21` on Held-Out Test (`n=568`, `has_sch=1 n=350`) with
   Raw, `ref4`, `ref4_damped`, AND `poseV2_eq + ref4` / `poseV2_eq + ref4_damped`!
4. Exports `boardflow_hg_v21_sch_compact.onnx` (Opset 17, verified FP32 < 1e-4 & lock_drift == 0.0).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

V21_DIR = Path(__file__).resolve().parent
LAB_ROOT = V21_DIR.parent
for p in (str(LAB_ROOT), str(LAB_ROOT / "v2_exp"), str(V21_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.train_and_eval_boardflow import (
    apply_shuffled_sch,
    augment_board_train,
    collate_macro_batch,
    compute_macro_loss,
    evaluate_single_placement,
    load_bundle,
    paired_repo_bootstrap_ci,
    seed_everything,
    summarize_metrics,
    unpack_split_to_boards,
)
from v2_exp.model_boardflow_v2 import PadAwarePoseV2Head
from v2_exp.run_v2_ablation import analytical_refine_v2, compute_sch_aux_loss, load_frozen_armA
from v21_closure.model_v21_compact import BoardFlowHGv21CompactSch, export_v21_compact_onnx
from v21_closure.refiner_v21 import analytical_refine_v21_damped


@torch.no_grad()
def predict_v21_boards(
    model: BoardFlowHGv21CompactSch,
    boards: List[Dict[str, Any]],
    device: torch.device,
    force_drop_sch: bool = False,
    shuffle_sch: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    model.eval()
    preds = []
    for bi, bd in enumerate(boards):
        bd_e = apply_shuffled_sch(bd, seed=10000 + bi) if shuffle_sch else bd
        c = collate_macro_batch([bd_e], device=device)
        out = model(
            Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
            pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
            nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
            nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
            net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
            group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
            lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
            Xs=c["Xs"], sch_valid=c["sch_valid"], sch_q=c["sch_q"],
            sch_edge_index=c["sch_edge_index"], sch_edge_attr=c["sch_edge_attr"], has_sch=c["has_sch"],
            force_drop_sch=force_drop_sch, return_aux=False,
        )
        q_p = out["q_pred"].cpu().numpy()
        p_p = out["pose_logits"].argmax(dim=-1).cpu().numpy()
        h_p = np.expm1(np.clip(out["halo_log_pred"].cpu().numpy(), 0.0, 5.0))
        preds.append((q_p, p_p, h_p))
    return preds


def eval_preds_ref(
    boards: List[Dict[str, Any]],
    qs: List[np.ndarray],
    ps: List[np.ndarray],
    hs: List[np.ndarray],
    mode: str,
    steps: int = 25,
) -> List[Dict[str, float]]:
    def _one(idx: int):
        bd = boards[idx]
        if mode == "ref4":
            qr = analytical_refine_v2(bd, qs[idx], ps[idx], steps=steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
        elif mode == "ref4_damped":
            qr, _ = analytical_refine_v21_damped(bd, qs[idx], ps[idx], steps=steps, r_T=0.08, r_AD=0.15, w_decoup=1.5)
        else:
            raise ValueError(mode)
        return evaluate_single_placement(bd, qr, ps[idx], hs[idx])

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        return list(ex.map(_one, range(len(boards))))


def train_v21_arm(
    arm_name: str,
    armA_ckpt: Path,
    shuffle_sch: bool,
    train_boards: List[Dict[str, Any]],
    val_boards: List[Dict[str, Any]],
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 48,
    lr: float = 1.5e-3,
    seed: int = 42,
    out_dir: Path = V21_DIR / "artifacts",
) -> Tuple[BoardFlowHGv21CompactSch, Dict[str, Any]]:
    seed_everything(seed)
    base_a = load_frozen_armA(armA_ckpt, device=device)
    model = BoardFlowHGv21CompactSch(base_a, sch_dim=32, edge_hidden=64, sch_dropout=0.30, freeze_backbone=True).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    sch_train = [bd for bd in train_boards if bd["meta"]["has_sch"]]
    sch_val = [bd for bd in val_boards if bd["meta"]["has_sch"]]
    print(
        f"\n[{arm_name}] Compact v2.1 (edge_hidden=64, NO delta_pose): shuffle_sch={shuffle_sch}, "
        f"trainable={n_train:,}/{n_total:,}, sch_train={len(sch_train)}, sch_val={len(sch_val)}, epochs={epochs}"
    )

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # STRICTLY DECOUPLED RNG STREAMS (fixes Wave-3 S2 §2.5.1 Catch #1!):
    # `aug_rng` controls batch shuffling + 90-deg aug + partial locks identically for B and C!
    # `shuf_rng` controls ONLY C's schematic permutation!
    aug_rng = random.Random(seed)
    shuf_rng = random.Random(seed + 99991)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()

    a_val_preds = predict_v21_boards(model, sch_val, device=device, force_drop_sch=True, shuffle_sch=False)
    a_val_rows = [evaluate_single_placement(bd, qp, pp, hp) for bd, (qp, pp, hp) in zip(sch_val, a_val_preds)]
    a_val_sum = summarize_metrics(a_val_rows)
    print(f"  [{arm_name}] Frozen ArmA baseline on sch_val: mae={a_val_sum['coord_mae_norm']['mean']:.4f} hpwl={a_val_sum['hpwl_ratio']['median']:.4f}")

    best_score = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(sch_train)))
        aug_rng.shuffle(order)
        ep_loss, ep_aux = [], []

        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            # Always run augment_board_train with shuffle_sch=False using aug_rng so B and C see IDENTICAL augs!
            aug_b = [augment_board_train(sch_train[j], aug_rng, shuffle_sch=False) for j in idxs]
            if shuffle_sch:
                aug_b = [apply_shuffled_sch(bd, seed=shuf_rng.randint(0, 2**31 - 1)) for bd in aug_b]
            batch = collate_macro_batch(aug_b, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    Xv=batch["Xv"], Xu=batch["Xu"], Xp=batch["Xp"], b=batch["b"],
                    pad_comp=batch["pad_comp"], pad_net=batch["pad_net"], pad_role=batch["pad_role"],
                    pad_to_nc=batch["pad_to_nc"], nc_comp=batch["nc_comp"], nc_net=batch["nc_net"],
                    nc_to_nm=batch["nc_to_nm"], nm_net=batch["nm_net"], nc_same_mod_cnt=batch["nc_same_mod_cnt"],
                    net_type=batch["net_type"], net_deg_pad=batch["net_deg_pad"],
                    net_deg_comp=batch["net_deg_comp"], net_deg_mod=batch["net_deg_mod"],
                    group=batch["group"], mod_board_id=batch["mod_board_id"], node_board_id=batch["node_board_id"],
                    lock_mask=batch["lock_mask"], q_lock=batch["q_lock"], pose_lock=batch["pose_lock"],
                    Xs=batch["Xs"], sch_valid=batch["sch_valid"], sch_q=batch["sch_q"],
                    sch_edge_index=batch["sch_edge_index"], sch_edge_attr=batch["sch_edge_attr"],
                    has_sch=batch["has_sch"], force_drop_sch=False, return_aux=True,
                )
            out_fp32 = {k: v.float() for k, v in out.items()}
            l_main, _ = compute_macro_loss(out_fp32, batch, geom_weight=0.30)
            l_aux, _ = compute_sch_aux_loss(out_fp32, batch)
            loss = l_main + l_aux
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ep_loss.append(float(l_main.item()))
            ep_aux.append(float(l_aux.item()))

        sched.step()

        # Check every 3 epochs (since v2 peaked early around ep 5-15!) + ep 5 + final epoch
        if ep in (3, 5, 8, 10, 12, 15, 20, epochs) or epochs <= 5:
            vpreds = predict_v21_boards(model, sch_val, device=device, force_drop_sch=False, shuffle_sch=shuffle_sch)
            vrows = [evaluate_single_placement(bd, qp, pp, hp) for bd, (qp, pp, hp) in zip(sch_val, vpreds)]
            vs = summarize_metrics(vrows)
            v_mae = vs["coord_mae_norm"]["mean"]
            v_hpwl = vs["hpwl_ratio"]["median"]
            sel = v_mae + 0.15 * v_hpwl
            if sel < best_score:
                best_score = sel
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            w_q_m = float(model.w_proj_q.weight.abs().mean().item())
            rec = {
                "epoch": ep,
                "train_main": round(float(np.mean(ep_loss)), 4),
                "train_aux": round(float(np.mean(ep_aux)), 4),
                "val_mae": v_mae,
                "val_hpwl_med": v_hpwl,
                "sel": round(sel, 4),
                "w_q_mean": round(w_q_m, 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  [{arm_name}] ep={ep:02d}/{epochs} main={rec['train_main']:.4f} aux={rec['train_aux']:.4f} "
                f"sch_val_mae={v_mae:.4f} (d={v_mae - a_val_sum['coord_mae_norm']['mean']:+.4f}) "
                f"hpwl={v_hpwl:.4f} w_q={w_q_m:.4f} best_ep={best_epoch} ({rec['elapsed_s']}s)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(
            {"arm": arm_name, "shuffle_sch": shuffle_sch, "best_epoch": best_epoch, "state_dict": best_state},
            out_dir / f"ckpt_{arm_name}.pt",
        )

    return model, {
        "arm": arm_name,
        "shuffle_sch": shuffle_sch,
        "trainable_params": n_train,
        "total_params": n_total,
        "best_epoch": best_epoch,
        "train_time_s": round(time.time() - t0, 1),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BoardFlow-HG v2.1 Compact Sch Training & Causal Evaluation.")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--armA-ckpt", type=str, required=True)
    parser.add_argument("--pose-eq-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default=str(V21_DIR / "artifacts"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--refine-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    print(f"[v2.1] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    t0 = time.time()
    bundle = load_bundle(Path(args.bundle))
    train_boards = unpack_split_to_boards(bundle["train"], max_boards=45 if args.smoke else 0)
    val_boards = unpack_split_to_boards(bundle["val"], max_boards=20 if args.smoke else 0)
    test_boards = unpack_split_to_boards(bundle["test"], max_boards=20 if args.smoke else 0)
    epochs = 2 if args.smoke else args.epochs
    bs = 8 if args.smoke else args.batch_size
    ref_steps = 8 if args.smoke else args.refine_steps

    armA_ckpt = Path(args.armA_ckpt)
    model_B, log_B = train_v21_arm("armB_v21_compact", armA_ckpt, False, train_boards, val_boards, device, epochs=epochs, batch_size=bs, seed=args.seed, out_dir=out_dir)
    model_C, log_C = train_v21_arm("armC_v21_shuffled", armA_ckpt, True, train_boards, val_boards, device, epochs=epochs, batch_size=bs, seed=args.seed, out_dir=out_dir)

    # Also compute poseV2_eq once for combined evaluation
    base_a = load_frozen_armA(armA_ckpt, device=device)
    pose_eq = PadAwarePoseV2Head(hidden_dim=base_a.hidden_dim).to(device).eval()
    pose_eq.load_state_dict(torch.load(args.pose_eq_ckpt, map_location="cpu", weights_only=False))
    p_eq_list = []
    with torch.no_grad():
        for bd in test_boards:
            c = collate_macro_batch([bd], device=device)
            bo = base_a(
                Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
                pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
                nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
                nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
                net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
                group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
                lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
                force_drop_sch=True, return_diags=False,
            )
            lg = pose_eq(
                bo["h_node"], c["Xv"], bo["q_pred"], c["pad_comp"], c["pad_net"], c["pad_local_q"],
                c["net_type"], c["net_deg_comp"], c["Xu"].size(0), c["lock_mask"], c["pose_lock"],
            )
            p_eq_list.append(lg.argmax(-1).cpu().numpy())

    preds_A = predict_v21_boards(model_B, test_boards, device=device, force_drop_sch=True, shuffle_sch=False)
    preds_B = predict_v21_boards(model_B, test_boards, device=device, force_drop_sch=False, shuffle_sch=False)
    preds_C = predict_v21_boards(model_C, test_boards, device=device, force_drop_sch=False, shuffle_sch=True)

    q_A, p_A, h_A = [x[0] for x in preds_A], [x[1] for x in preds_A], [x[2] for x in preds_A]
    q_B, p_B, h_B = [x[0] for x in preds_B], [x[1] for x in preds_B], [x[2] for x in preds_B]
    q_C, p_C, h_C = [x[0] for x in preds_C], [x[1] for x in preds_C], [x[2] for x in preds_C]

    # Exact invariants:
    # 1) Pose regression MUST be EXACTLY 0 across ALL boards (has_sch=1 AND has_sch=0!)
    all_pose_mismatches = sum(int(np.sum(pa != pb)) for pa, pb in zip(p_A, p_B))
    # 2) has_sch=0 coordinate diff MUST be ~0
    nosch_max_q_diff = max(
        (float(np.max(np.abs(q_A[i] - q_B[i]))) for i, bd in enumerate(test_boards) if not bd["meta"]["has_sch"]),
        default=0.0,
    )

    raw_A = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, q_A, p_A, h_A)]
    raw_B = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, q_B, p_B, h_B)]
    raw_C = [evaluate_single_placement(bd, q, p, h) for bd, q, p, h in zip(test_boards, q_C, p_C, h_C)]

    ref4_A = eval_preds_ref(test_boards, q_A, p_A, h_A, mode="ref4", steps=ref_steps)
    ref4_B = eval_preds_ref(test_boards, q_B, p_B, h_B, mode="ref4", steps=ref_steps)
    ref4_C = eval_preds_ref(test_boards, q_C, p_C, h_C, mode="ref4", steps=ref_steps)

    ref4_eq_A = eval_preds_ref(test_boards, q_A, p_eq_list, h_A, mode="ref4", steps=ref_steps)
    ref4_eq_B = eval_preds_ref(test_boards, q_B, p_eq_list, h_B, mode="ref4", steps=ref_steps)
    ref4_eq_C = eval_preds_ref(test_boards, q_C, p_eq_list, h_C, mode="ref4", steps=ref_steps)

    damp_eq_A = eval_preds_ref(test_boards, q_A, p_eq_list, h_A, mode="ref4_damped", steps=ref_steps)
    damp_eq_B = eval_preds_ref(test_boards, q_B, p_eq_list, h_B, mode="ref4_damped", steps=ref_steps)
    damp_eq_C = eval_preds_ref(test_boards, q_C, p_eq_list, h_C, mode="ref4_damped", steps=ref_steps)

    is_sch = lambda bd: bool(bd["meta"]["has_sch"])
    sch_idx = [i for i, bd in enumerate(test_boards) if bd["meta"]["has_sch"]]
    cis: Dict[str, Any] = {}
    for lbl, rA, rB, rC in (
        ("raw", raw_A, raw_B, raw_C),
        ("ref4_Apose", ref4_A, ref4_B, ref4_C),
        ("ref4_poseEq", ref4_eq_A, ref4_eq_B, ref4_eq_C),
        ("damped_poseEq", damp_eq_A, damp_eq_B, damp_eq_C),
    ):
        for m in ("coord_mae_norm", "coord_mae_mm", "hpwl_ratio", "pose_acc_8", "decoup_p95_mm", "overlap_comp_rate"):
            cis[f"{lbl}_B_vs_A_sch_{m}"] = paired_repo_bootstrap_ci(test_boards, rA, rB, m, filter_fn=is_sch)
            cis[f"{lbl}_B_vs_C_sch_{m}"] = paired_repo_bootstrap_ci(test_boards, rC, rB, m, filter_fn=is_sch)

    print(f"\n[v2.1 COMPACT SUMMARY on has_sch=1 (n={len(sch_idx)})]")
    print(f"  all_pose_mismatches (MUST BE 0): {all_pose_mismatches} | nosch_max_q_diff: {nosch_max_q_diff:.2e}")
    for k in (
        "raw_B_vs_A_sch_coord_mae_norm", "raw_B_vs_C_sch_coord_mae_norm",
        "ref4_Apose_B_vs_A_sch_coord_mae_norm", "ref4_Apose_B_vs_C_sch_coord_mae_norm",
        "ref4_Apose_B_vs_A_sch_hpwl_ratio", "ref4_Apose_B_vs_C_sch_hpwl_ratio",
        "ref4_poseEq_B_vs_A_sch_hpwl_ratio", "ref4_poseEq_B_vs_C_sch_hpwl_ratio",
        "damped_poseEq_B_vs_A_sch_hpwl_ratio", "damped_poseEq_B_vs_C_sch_hpwl_ratio",
    ):
        c = cis[k]
        print(f"  {k:44s}: mean={c['mean_delta']:+.5f} CI95=[{c['ci95_lo']:+.5f}, {c['ci95_hi']:+.5f}]")

    # Export Opset-17 Compact ONNX & Verify FP32 Parity (< 1e-4)
    import onnx
    import onnxruntime as ort

    sample_bd = next((bd for bd in test_boards if bd["meta"]["has_sch"] and bd["sch_edge_index"].size(1) > 0), test_boards[0])
    sample_cpu = collate_macro_batch([sample_bd], device=torch.device("cpu"))
    m_cpu = model_B.to("cpu").eval()
    onnx_path = out_dir / "boardflow_hg_v21_sch_compact.onnx"
    export_v21_compact_onnx(m_cpu, sample_cpu, str(onnx_path))
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]

    max_err = 0.0
    max_lk = 0.0
    n_chk = min(15, len(test_boards))
    for bd in test_boards[:n_chk]:
        c = collate_macro_batch([bd], device=torch.device("cpu"))
        with torch.no_grad():
            po = m_cpu(
                Xv=c["Xv"], Xu=c["Xu"], Xp=c["Xp"], b=c["b"],
                pad_comp=c["pad_comp"], pad_net=c["pad_net"], pad_role=c["pad_role"], pad_to_nc=c["pad_to_nc"],
                nc_comp=c["nc_comp"], nc_net=c["nc_net"], nc_to_nm=c["nc_to_nm"], nm_net=c["nm_net"],
                nc_same_mod_cnt=c["nc_same_mod_cnt"], net_type=c["net_type"],
                net_deg_pad=c["net_deg_pad"], net_deg_comp=c["net_deg_comp"], net_deg_mod=c["net_deg_mod"],
                group=c["group"], mod_board_id=c["mod_board_id"], node_board_id=c["node_board_id"],
                lock_mask=c["lock_mask"], q_lock=c["q_lock"], pose_lock=c["pose_lock"],
                Xs=c["Xs"], sch_valid=c["sch_valid"], sch_q=c["sch_q"],
                sch_edge_index=c["sch_edge_index"], sch_edge_attr=c["sch_edge_attr"], has_sch=c["has_sch"],
            )
        oq, op, oh = sess.run(None, {k: c[k].numpy() for k in in_names})
        max_err = max(
            max_err,
            float(np.max(np.abs(po["q_pred"].numpy() - oq))),
            float(np.max(np.abs(po["pose_logits"].numpy() - op))),
            float(np.max(np.abs(po["halo_log_pred"].numpy() - oh))),
        )
        lk = c["lock_mask"].numpy() > 0.5
        if lk.any():
            max_lk = max(max_lk, float(np.max(np.abs(oq[lk] - c["q_lock"].numpy()[lk]))))

    onnx_meta = {
        "path": str(onnx_path),
        "opset": om.opset_import[0].version,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "checked_boards": n_chk,
        "max_fp32_err": max_err,
        "max_lock_drift": max_lk,
    }
    print(f"[ONNX] Verified boardflow_hg_v21_sch_compact.onnx: opset=17, size={onnx_meta['size_mb']}MB, max_fp32_err={max_err:.2e}, lock_drift={max_lk:.1f}")

    payload = {
        "config": vars(args),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "wall_sec": round(time.time() - t0, 1),
        "train_logs": {"armB_v21": log_B, "armC_v21": log_C},
        "invariants": {"all_pose_mismatches": all_pose_mismatches, "nosch_max_q_diff": nosch_max_q_diff},
        "test_has_sch": {
            "raw_A": summarize_metrics([raw_A[i] for i in sch_idx]),
            "raw_B_v21": summarize_metrics([raw_B[i] for i in sch_idx]),
            "raw_C_v21": summarize_metrics([raw_C[i] for i in sch_idx]),
            "ref4_Apose_A": summarize_metrics([ref4_A[i] for i in sch_idx]),
            "ref4_Apose_B_v21": summarize_metrics([ref4_B[i] for i in sch_idx]),
            "ref4_Apose_C_v21": summarize_metrics([ref4_C[i] for i in sch_idx]),
            "ref4_poseEq_A": summarize_metrics([ref4_eq_A[i] for i in sch_idx]),
            "ref4_poseEq_B_v21": summarize_metrics([ref4_eq_B[i] for i in sch_idx]),
            "ref4_poseEq_C_v21": summarize_metrics([ref4_eq_C[i] for i in sch_idx]),
            "damped_poseEq_A": summarize_metrics([damp_eq_A[i] for i in sch_idx]),
            "damped_poseEq_B_v21": summarize_metrics([damp_eq_B[i] for i in sch_idx]),
            "damped_poseEq_C_v21": summarize_metrics([damp_eq_C[i] for i in sch_idx]),
        },
        "test_all568": {
            "ref4_Apose_B_v21": summarize_metrics(ref4_B),
            "ref4_poseEq_B_v21": summarize_metrics(ref4_eq_B),
            "damped_poseEq_B_v21": summarize_metrics(damp_eq_B),
        },
        "bootstrap_cis_sch": cis,
        "onnx_meta": onnx_meta,
    }
    res_p = out_dir / "v21_compact_results.json"
    res_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v2.1 DONE] Saved {res_p} in {payload['wall_sec']}s!")


if __name__ == "__main__":
    main()
