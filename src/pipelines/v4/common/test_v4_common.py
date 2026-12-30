# -*- coding: utf-8 -*-
"""Mathematical unit tests verifying all V4 HTML Audit P0 fixes in `src/pipelines/v4/common/`."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

OXME_ROOT = Path(__file__).resolve().parents[4]
for _p in (str(OXME_ROOT), str(OXME_ROOT / "src" / "core" / "draft")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3_src.sch_models import SchLayoutGPS  # noqa: E402
from src.pipelines.v4.common.draft_ckpt_expand import expand_draft_v34_to_v35_ckpt  # noqa: E402
from src.pipelines.v4.common.losses_ranking_v4 import (  # noqa: E402
    INFORM_LOGVAR_MAX,
    INFORM_LOGVAR_MIN,
    btt_tie_loss,
    clamp_inform_logvar,
    inform_vib_kl_loss,
    pop_second_order_margin_loss,
    tie_aware_listmle_loss,
    unbiased_card_hsic_loss,
    zscore_to_bandrank_tier,
)
from src.pipelines.v4.common.optimizers_v4 import (  # noqa: E402
    HybridNorMuonAdamW,
    PriorSafeFAMO,
    build_clean_param_groups_v4,
    is_normuon_hidden_matrix,
)


def test_o1_draft_ckpt_expand_bit_identical() -> None:
    torch.manual_seed(42)
    m34 = SchLayoutGPS(node_feat_dim=44, pin_side_dim=12).eval()
    sd35 = expand_draft_v34_to_v35_ckpt(m34.state_dict(), old_node_dim=44, new_node_dim=52, old_max_grids=8.0, new_max_grids=12.0)
    m35 = SchLayoutGPS(node_feat_dim=52, pin_side_dim=12).eval()
    m35.load_state_dict(sd35, strict=True)

    n = 18
    nf44 = torch.randn(n, 44)
    extra8 = torch.randn(n, 8) * 3.7  # arbitrary non-zero V4 occupancy features!
    nf52 = torch.cat([nf44, extra8], dim=-1)
    pin12 = torch.randn(n, 12)
    adj = torch.rand(m34.layers[0].num_relations, n, n) * 0.2

    with torch.no_grad():
        o34 = m34(nf44, adj, pin12)
        o35 = m35(nf52, adj, pin12)

    for idx, name in enumerate(["block_pair_logits", "flow_coords", "pin_axis_logits", "net_policy_logits"]):
        diff = float((o34[idx] - o35[idx]).abs().max().item())
        assert diff < 1e-5, f"{name} step-0 mismatch: {diff}"

    # slot_prior[:, :6] identical; slot_prior[:, 6:8] * 12.0 == v34[:, 6:8] * 8.0
    diff_slot_head = float((o34[4][:, :6] - o35[4][:, :6]).abs().max().item())
    diff_slot_mm = float((o34[4][:, 6:8] * 8.0 - o35[4][:, 6:8] * 12.0).abs().max().item())
    assert diff_slot_head < 1e-5, f"slot[:6] mismatch: {diff_slot_head}"
    assert diff_slot_mm < 1e-5, f"slot[6:8] mm-scale mismatch: {diff_slot_mm}"
    print("[PASS] O1: Draft v3.4 (44d) -> v3.5 (52d) 6-matrix + 8/12 scale expansion is step-0 bit-identical!")


def test_o7_o8_o12_normuon_guards_and_on_device() -> None:
    # O8: graph_fc1 & score_fc1 MUST be excluded
    assert not is_normuon_hidden_matrix("graph_fc1.weight", torch.zeros(64, 256), allow_fc1=True)
    assert not is_normuon_hidden_matrix("score_fc1.weight", torch.zeros(128, 328), allow_fc1=True)
    assert not is_normuon_hidden_matrix("block_fc1.weight", torch.zeros(128, 192), allow_fc1=False)
    assert is_normuon_hidden_matrix("layers.0.ffn1.weight", torch.zeros(256, 128), allow_fc1=False)

    # O7: Track A FT guard refuses NorMuon
    lin = nn.Linear(64, 64)
    raised = False
    try:
        build_clean_param_groups_v4(lin.named_parameters(), lr=1e-4, weight_decay=1e-3, is_scratch=False, use_normuon=True)
    except ValueError:
        raised = True
    assert raised, "Track A FT guard failed to block NorMuon!"

    # O12: On-device step runs cleanly and preserves exact 0.2*lr RMS update scale
    torch.manual_seed(7)
    w = nn.Parameter(torch.randn(64, 128))
    w0 = w.detach().clone()
    opt = HybridNorMuonAdamW([{"params": [w], "lr": 1e-2, "weight_decay": 0.0, "use_normuon": True}])
    w.grad = torch.randn_like(w)
    opt.step()
    rms_step = float((w - w0).pow(2).mean().sqrt().item())
    assert abs(rms_step - 0.2 * 1e-2) < 1e-5, f"Expected exact 0.2*lr RMS={2e-3}, got {rms_step}"
    print("[PASS] O7/O8/O12: NorMuon Track-A guard, head exclusions, and exact on-device 0.2*lr RMS verified!")


def test_o3_o10_famo_masked_jacobian_and_floor() -> None:
    famo = PriorSafeFAMO(prior_weights=[0.5, 0.3, 0.2], device=torch.device("cpu"), min_weight_ratio=0.5)
    l_pre = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
    mask = torch.tensor([True, True, False])  # Task 2 inactive!
    _ = famo.combine_losses(l_pre, valid_mask=mask)
    xi2_before = float(famo.xi[2].item())
    famo.update(torch.tensor([0.5, 0.9, 999.0]), valid_mask=mask)
    assert float(famo.xi.grad[2].item()) == 0.0, f"Inactive task 2 leaked grad={famo.xi.grad[2].item()}"
    assert abs(float(famo.xi[2].item()) - xi2_before) < 1e-7, "Inactive task 2 logit moved!"
    # Even under extreme adversarial updates, floor holds
    with torch.no_grad():
        famo.xi[:] = torch.tensor([-3.0, 3.0, 3.0])
    ws = famo.current_weights()
    assert ws[0] >= 0.5 * 0.5 - 1e-6, f"Weight floor violated: {ws}"
    print("[PASS] O3/O10: PriorSafeFAMO exact zero grad on inactive tasks + weight floor verified!")


def test_r2_tie_aware_listmle_mask_invariance() -> None:
    torch.manual_seed(0)
    s_clean = torch.tensor([[2.0, 1.0, 0.2, -0.5, 0.0, 0.0]], requires_grad=True)
    s_poison = torch.tensor([[2.0, 1.0, 0.2, -0.5, 99.0, -99.0]], requires_grad=True)
    u = torch.tensor([[1.0, 0.8, 0.5, 0.1, -1e9, -1e9]])
    cm = torch.tensor([[True, True, True, True, False, False]])

    l1 = tie_aware_listmle_loss(s_clean, u, mask=cm, tie_eps=0.03)
    l2 = tie_aware_listmle_loss(s_poison, u, mask=cm, tie_eps=0.03)
    assert abs(float(l1.item() - l2.item())) < 1e-6, f"Masked dummy logits leaked: {l1.item()} vs {l2.item()}"
    l2.backward()
    assert float(s_poison.grad[0, 4:].abs().max().item()) == 0.0, "Non-zero grad on masked dummy slots!"
    print("[PASS] R2: tie_aware_listmle_loss is 100% invariant to masked padded dummy slots!")


def test_r3_r7_unbiased_hsic_no_nan_and_zero_floor() -> None:
    torch.manual_seed(123)
    # 1. Duplicate rows MUST yield finite gradients (no cdist sqrt(0) NaN!)
    h_base = torch.randn(16, 32)
    h_dup = torch.cat([h_base, h_base[:4]], dim=0).requires_grad_(True)
    cad_oh = torch.eye(3)[torch.arange(20) % 3]
    cont = torch.randn(20, 1)
    loss_dup = unbiased_card_hsic_loss(h_dup, cat_onehot=cad_oh, cont_feats=cont, normalize_cka=True)
    loss_dup.backward()
    assert torch.isfinite(loss_dup) and torch.isfinite(h_dup.grad).all(), "NaN/Inf gradient on duplicate rows!"

    # 2. Under true independence vs correlated embeddings
    h_ind = torch.randn(96, 32)
    c_ind = torch.eye(3)[torch.arange(96) % 3]
    val_ind = float(unbiased_card_hsic_loss(h_ind, cat_onehot=c_ind, normalize_cka=True).item())

    h_corr = h_ind.clone()
    h_corr[:, :3] += 2.5 * c_ind
    val_corr = float(unbiased_card_hsic_loss(h_corr, cat_onehot=c_ind, normalize_cka=True).item())
    assert val_ind < 0.05, f"Unbiased CKA under H0 too high: {val_ind}"
    assert val_corr > 0.35, f"Unbiased CKA under strong CAD correlation too weak: {val_corr}"
    print(f"[PASS] R3/R7: Unbiased CARD-HSIC/CKA finite on duplicates; H0={val_ind:.4f} vs Correlated={val_corr:.4f}!")


def test_r4_r6_r10_btt_pop_inform_bandrank() -> None:
    # R10: BTT non-zero grad even at |dr|=25
    dr = torch.tensor([25.0, -25.0, 0.0], requires_grad=True)
    l_btt = btt_tie_loss(dr, theta=1.30).sum()
    l_btt.backward()
    assert abs(float(dr.grad[0].item()) - 1.0) < 1e-4 and abs(float(dr.grad[1].item()) + 1.0) < 1e-4
    assert abs(float(dr.grad[2].item())) < 1e-6

    # R10: PoP within-engine masking
    s_r = torch.tensor([1.0, 0.5])
    w_r = torch.tensor([0.2, 0.8])
    l_pop = pop_second_order_margin_loss(
        s_r, w_r, extra_gap=0.0,
        strong_engine_ids=torch.tensor([0, 1]),
        weak_engine_ids=torch.tensor([0, 2]),
    )
    # Only pair (0, 0) matches engine_id=0 -> softplus(-(1.0 - 0.2))
    expected = math.log1p(math.exp(-0.8))
    assert abs(float(l_pop.item()) - expected) < 1e-5, f"Within-engine PoP mismatch: {l_pop.item()} vs {expected}"

    # R4: Unified logvar clamp
    lv = clamp_inform_logvar(torch.tensor([-9.0, 5.0]))
    assert float(lv[0].item()) == INFORM_LOGVAR_MIN and float(lv[1].item()) == INFORM_LOGVAR_MAX
    assert torch.isfinite(inform_vib_kl_loss(torch.zeros(4, 8), torch.full((4, 8), -9.0)))

    # R6: z-score BandRank tier mapping
    tiers = zscore_to_bandrank_tier(torch.tensor([-1.2, -0.3, 0.4, 1.5, 1.5]), is_defect=torch.tensor([0, 0, 0, 0, 1]))
    assert tiers.tolist() == [0, 1, 2, 3, 0], f"Unexpected tiers: {tiers.tolist()}"
    print("[PASS] R4/R6/R10: Unclamped BTT, within-engine PoP, unified InfoRM clamp, and SD-equated BandRank verified!")


if __name__ == "__main__":
    test_o1_draft_ckpt_expand_bit_identical()
    test_o7_o8_o12_normuon_guards_and_on_device()
    test_o3_o10_famo_masked_jacobian_and_floor()
    test_r2_tie_aware_listmle_mask_invariance()
    test_r3_r7_unbiased_hsic_no_nan_and_zero_floor()
    test_r4_r6_r10_btt_pop_inform_bandrank()
    print("\nALL V4 COMMON MATH & AUDIT TESTS PASSED!")
