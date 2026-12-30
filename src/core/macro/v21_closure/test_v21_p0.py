"""Local Pure-CPU P0 Test + Pre-Colab ONNX Latency Benchmark for BoardFlow-HG v2.1 Compact."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import onnx
import onnxruntime as ort
import torch

V21_DIR = Path(__file__).resolve().parent
LAB_ROOT = V21_DIR.parent
for p in (str(LAB_ROOT), str(LAB_ROOT / "v2_exp"), str(V21_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.train_and_eval_boardflow import collate_macro_batch, load_bundle, unpack_split_to_boards
from tests.test_boardflow_p0 import make_synthetic_board
from v2_exp.run_v2_ablation import compute_sch_aux_loss, load_frozen_armA
from v21_closure.model_v21_compact import BoardFlowHGv21CompactSch, export_v21_compact_onnx


def main() -> None:
    print("=== BoardFlow-HG v2.1 Compact P0 Tests & Pre-Colab Latency Check ===")
    torch.manual_seed(0)
    base_a = load_frozen_armA(LAB_ROOT / "artifacts" / "ckpt_armA_netlist_hier.pt", device=torch.device("cpu"))
    m = BoardFlowHGv21CompactSch(base_a, sch_dim=32, edge_hidden=64, sch_dropout=0.0, freeze_backbone=True).eval()

    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    inp = make_synthetic_board(V=40, U_sig=20, n_mods=5, pwr_fanout=30, n_locked=5, has_sch=True, n_sch_edges=70, seed=42)

    # 1. Init bit-exact to frozen Arm A
    with torch.no_grad():
        oA = base_a(**inp, force_drop_sch=True)
        o0 = m(**inp)
    for k in ("q_pred", "pose_logits", "halo_log_pred"):
        assert torch.equal(oA[k], o0[k]), f"Init diverged on {k}"
    print(f"[PASS] v2.1 P0-1 (Init Bit-Exact): trainable_params={n_tr:,} (vs v2 231,307)")

    # 2. Gradient flow + pose_logits STRICTLY UNCHANGED even after training with has_sch=1!
    m.train()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=2e-2)
    inp_b = dict(inp)
    inp_b["Y_q"] = torch.randn((40, 2)) * 0.3
    for _ in range(3):
        opt.zero_grad()
        o = m(**inp, return_aux=True)
        l_aux, _ = compute_sch_aux_loss(o, inp_b)
        loss = (o["q_pred"] - inp_b["Y_q"]).pow(2).mean() + l_aux
        loss.backward()
        opt.step()

    m.eval()
    with torch.no_grad():
        o_on = m(**inp)
        inp_off = dict(inp)
        inp_off["has_sch"] = torch.zeros((1, 1), dtype=torch.float32)
        o_off = m(**inp_off)

    assert torch.equal(oA["pose_logits"], o_on["pose_logits"]), "pose_logits changed with has_sch=1!"
    for k in ("q_pred", "pose_logits", "halo_log_pred"):
        assert torch.equal(oA[k], o_off[k]), f"Post-train has_sch=0 diverged on {k}"
    dq = float((o_on["q_pred"] - oA["q_pred"]).abs().max().item())
    lk = inp["lock_mask"] > 0.5
    lk_d = float((o_on["q_pred"][lk] - inp["q_lock"][lk]).abs().max().item())
    assert dq > 1e-4 and lk_d == 0.0
    print(f"[PASS] v2.1 P0-2 (Zero Pose Drift & Bit-Exact has_sch=0): pose_diff=0.0, q_delta_on={dq:.4f}, lock_drift=0.0")

    # 3. Opset-17 ONNX Export + Local CPU P50/P95 Latency Benchmark on 100 REAL Test Boards (incl. largest!)
    bundle = load_bundle(LAB_ROOT / "data" / "boardflow_macro_v1.pt.gz")
    test_bds = unpack_split_to_boards(bundle["test"])
    sample_bd = next(bd for bd in test_bds if bd["meta"]["has_sch"] and bd["sch_edge_index"].size(1) > 0)
    sample_c = collate_macro_batch([sample_bd], device=torch.device("cpu"))

    with tempfile.TemporaryDirectory() as td:
        p_onnx = str(Path(td) / "v21_compact_bench.onnx")
        export_v21_compact_onnx(m, sample_c, p_onnx)
        om = onnx.load(p_onnx)
        onnx.checker.check_model(om)
        sess = ort.InferenceSession(p_onnx, providers=["CPUExecutionProvider"])
        in_names = [i.name for i in sess.get_inputs()]

        # FP32 parity on 10 diverse real boards
        max_err = 0.0
        for bd in test_bds[:10]:
            c = collate_macro_batch([bd], device=torch.device("cpu"))
            with torch.no_grad():
                po = m(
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
            max_err = max(max_err, float(np.max(np.abs(po["q_pred"].numpy() - oq))), float(np.max(np.abs(po["pose_logits"].numpy() - op))), float(np.max(np.abs(po["halo_log_pred"].numpy() - oh))))
        assert max_err < 1e-4, f"Parity failed: {max_err:.2e}"
        print(f"[PASS] v2.1 P0-3 (Opset-17 ONNX FP32 Parity): size={Path(p_onnx).stat().st_size/1e6:.2f}MB, max_fp32_err={max_err:.2e} < 1e-4")

        # Warmup + Full 568-board real local CPU latency benchmark BEFORE spending any Colab CU!
        for bd in test_bds[:3]:
            c = collate_macro_batch([bd], device=torch.device("cpu"))
            sess.run(None, {k: c[k].numpy() for k in in_names})
        times_all, times_sch, times_large = [], [], []
        for bd in test_bds:
            c = collate_macro_batch([bd], device=torch.device("cpu"))
            feed = {k: c[k].numpy() for k in in_names}
            t0 = time.perf_counter()
            sess.run(None, feed)
            dt = (time.perf_counter() - t0) * 1000.0
            times_all.append(dt)
            if bd["meta"]["has_sch"]:
                times_sch.append(dt)
            if bd["meta"]["num_comps"] >= 200:
                times_large.append(dt)
        a_all, a_sch, a_lg = np.asarray(times_all), np.asarray(times_sch), np.asarray(times_large)
        print(
            f"[BENCH] PRE-COLAB CPU ONNX LATENCY (ALL 568 TEST BOARDS): "
            f"ALL P50={np.percentile(a_all,50):.2f}ms P95={np.percentile(a_all,95):.2f}ms max={a_all.max():.2f}ms | "
            f"SCH(350) P50={np.percentile(a_sch,50):.2f}ms P95={np.percentile(a_sch,95):.2f}ms | "
            f"LARGE 200+(13) P50={np.percentile(a_lg,50):.2f}ms P95={np.percentile(a_lg,95):.2f}ms"
        )
    print("=== ALL v2.1 P0 TESTS PASSED 100% ===")


if __name__ == "__main__":
    main()
