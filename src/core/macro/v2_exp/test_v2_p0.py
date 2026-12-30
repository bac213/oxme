"""Local Pure-CPU P0 Verification Suite for BoardFlow-HG v2 (must pass 100% BEFORE Colab GPU!)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import onnxruntime as ort
import torch

V2_DIR = Path(__file__).resolve().parent
LAB_ROOT = V2_DIR.parent
for p in (str(LAB_ROOT), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.model_boardflow_hg import BoardFlowHG
from tests.test_boardflow_p0 import make_synthetic_board
from v2_exp.model_boardflow_v2 import (
    BoardFlowHGv2SchAdapter,
    PadAwarePoseV2Head,
    compute_c2_symmetry_pose_loss,
    export_v2_sch_onnx,
)
from v2_exp.run_v2_ablation import compute_sch_aux_loss, load_frozen_armA


def main() -> None:
    print("=== BoardFlow-HG v2 Local Pure-CPU P0 Tests ===")
    torch.manual_seed(0)

    # Load actual archived Arm A checkpoint on CPU!
    armA_ckpt = LAB_ROOT / "artifacts" / "ckpt_armA_netlist_hier.pt"
    base_a = load_frozen_armA(armA_ckpt, device=torch.device("cpu"))
    v2 = BoardFlowHGv2SchAdapter(base_a, sch_dim=64, sch_dropout=0.0, freeze_backbone=True).eval()

    # Verify backbone params are strictly frozen
    assert all(not p.requires_grad for p in v2.base_model.parameters()), "Backbone is NOT frozen!"
    n_tr = sum(p.numel() for p in v2.parameters() if p.requires_grad)
    assert n_tr > 50_000, f"Too few trainable adapter params: {n_tr}"

    inp = make_synthetic_board(V=40, U_sig=20, n_mods=5, pwr_fanout=30, n_locked=5, has_sch=True, n_sch_edges=70, seed=42)

    # Test 1: At init (even with has_sch=1), BIT-FOR-BIT identical to frozen Arm A!
    with torch.no_grad():
        o_a = base_a(**inp, force_drop_sch=True)
        o_v2_init = v2(**inp)
    for k in ("q_pred", "pose_logits", "halo_log_pred"):
        assert torch.equal(o_a[k], o_v2_init[k]), f"Init v2 SchAdapter diverged from frozen Arm A on {k}!"
    print(f"[PASS] v2 P0-1 (Init Bit-Exact to Frozen Arm A): trainable_adapter_params={n_tr:,}")

    # Test 2: Gradient flow into SchEncoderV2, SchCrossProp, and W_proj_q from Step 1 + Aux Losses!
    v2.train()
    opt = torch.optim.Adam([p for p in v2.parameters() if p.requires_grad], lr=2e-2)
    inp_b = dict(inp)
    inp_b["Y_q"] = torch.randn((40, 2)) * 0.3
    for _ in range(3):
        opt.zero_grad()
        o = v2(**inp, return_aux=True)
        l_aux, _ = compute_sch_aux_loss(o, inp_b)
        loss = (o["q_pred"] - inp_b["Y_q"]).pow(2).mean() + l_aux
        loss.backward()
        opt.step()

    wq_n = float(v2.w_proj_q.weight.abs().max().item())
    enc_g = float(v2.sch_enc.in_mlp[0].weight.grad.abs().max().item())
    assert wq_n > 1e-4 and enc_g > 1e-6, f"Adapter gradients failed! wq={wq_n}, enc_g={enc_g}"
    print(f"[PASS] v2 P0-2 (Gradient Flow + Aux Loss): w_proj_q_max={wq_n:.4f}, sch_enc_grad={enc_g:.4e}")

    # Test 3: Post-training `has_sch=0` is STILL BIT-FOR-BIT identical to frozen Arm A, AND lock drift == 0.0!
    v2.eval()
    inp_nosch = dict(inp)
    inp_nosch["has_sch"] = torch.zeros((1, 1), dtype=torch.float32)
    with torch.no_grad():
        o_v2_off = v2(**inp_nosch)
        o_v2_on = v2(**inp)
    for k in ("q_pred", "pose_logits", "halo_log_pred"):
        assert torch.equal(o_a[k], o_v2_off[k]), f"Post-train has_sch=0 diverged from frozen Arm A on {k}!"
    delta_on = float((o_v2_on["q_pred"] - o_a["q_pred"]).abs().max().item())
    lk = inp["lock_mask"] > 0.5
    lk_drift = float((o_v2_on["q_pred"][lk] - inp["q_lock"][lk]).abs().max().item())
    assert delta_on > 1e-4 and lk_drift == 0.0, f"delta_on={delta_on}, lk_drift={lk_drift}"
    print(f"[PASS] v2 P0-3 (Post-Train has_sch=0 Bit-Exact & Lock Drift=0): delta_on={delta_on:.4f}, lock_drift={lk_drift:.1f}")

    # Test 4: Opset-17 ONNX Export + ORT CPU FP32 Parity < 1e-4 across dynamic shapes (incl. has_sch=0 & E_sch=0)
    with tempfile.TemporaryDirectory() as td:
        onnx_p = str(Path(td) / "v2_sch_test.onnx")
        export_v2_sch_onnx(v2, inp, onnx_p)
        om = onnx.load(onnx_p)
        onnx.checker.check_model(om)
        assert om.opset_import[0].version == 17
        sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
        in_names = [i.name for i in sess.get_inputs()]
        cases = [
            make_synthetic_board(V=20, U_sig=10, n_mods=3, pwr_fanout=15, n_locked=3, has_sch=True, n_sch_edges=30, seed=1),
            make_synthetic_board(V=90, U_sig=50, n_mods=9, pwr_fanout=70, n_locked=6, has_sch=True, n_sch_edges=150, seed=2),
            make_synthetic_board(V=35, U_sig=18, n_mods=4, pwr_fanout=25, n_locked=0, has_sch=False, n_sch_edges=0, seed=3),
            make_synthetic_board(V=25, U_sig=12, n_mods=4, pwr_fanout=20, n_locked=4, has_sch=True, n_sch_edges=0, seed=4),
        ]
        max_err = 0.0
        for c in cases:
            with torch.no_grad():
                po = v2(**c)
            oq, op, oh = sess.run(None, {k: c[k].numpy() for k in in_names})
            max_err = max(
                max_err,
                float(np.max(np.abs(po["q_pred"].numpy() - oq))),
                float(np.max(np.abs(po["pose_logits"].numpy() - op))),
                float(np.max(np.abs(po["halo_log_pred"].numpy() - oh))),
            )
        assert max_err < 1e-4, f"v2 ONNX parity failed: {max_err:.2e}"
        print(f"[PASS] v2 P0-4 (Opset-17 ONNX Dynamic Parity): max_fp32_err={max_err:.2e} < 1e-4")

    # Test 5: C_2 Symmetry Pose Loss + PadAwarePoseV2Head forward/backward
    phead = PadAwarePoseV2Head(hidden_dim=base_a.hidden_dim)
    pad_local_q = torch.randn((inp["Xp"].size(0), 2)) * 0.02
    logits = phead(
        o_a["h_node"], inp["Xv"], o_a["q_pred"], inp["pad_comp"], inp["pad_net"], pad_local_q,
        inp["net_type"], inp["net_deg_comp"], inp["Xu"].size(0), inp["lock_mask"], inp["pose_lock"],
    )
    y_pose = torch.randint(0, 8, (40,))
    loss_p = compute_c2_symmetry_pose_loss(logits, y_pose, inp["Xv"], inp["lock_mask"] < 0.5)
    loss_p.backward()
    assert torch.isfinite(loss_p) and float(phead.align_scale.grad.abs().item()) > 0.0
    print(f"[PASS] v2 P0-5 (PoseV2 C2 Loss & Pad-Align Grad): loss={loss_p.item():.4f}, align_scale_grad={phead.align_scale.grad.item():.4e}")
    print("=== ALL 5 v2 P0 TESTS PASSED 100% ===")


if __name__ == "__main__":
    main()
