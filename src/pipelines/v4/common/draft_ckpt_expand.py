# -*- coding: utf-8 -*-
"""Exact Step-0 Bit-Identical Checkpoint Expander for `Draft v3.4 (44d) -> Draft v3.5 (52d)` Track A FT.

Resolves V4 HTML Audit `P0-Bug O1`:
  In `SchLayoutGPS` (`sch_models.py:159-265`):
    - `x_in = torch.cat([node_feats, pin_side_feats], dim=-1)`
    - `hx   = torch.cat([h, x_in], dim=-1)`
    - `net_in = torch.cat([hx, var_blk, blk_spread, flow_coords, var_flow], dim=-1)`
  Expanding `node_feats` from `44 -> 52` (+8 label/flag occupancy dims at cols `44:52`) shifts
  `pin_side_feats` from `44:56 -> 52:64` AND expands **ALL 6 matrices**:
    1. `input_proj.weight`  : `[H, 56 -> 64]`  (insert 8 zero cols at col `44`)
    2. `block_fc1.weight`   : `[H, H+56 -> H+64]` (insert 8 zero cols at col `H+44`)
    3. `flow_fc1.weight`    : `[H, H+56 -> H+64]` (insert 8 zero cols at col `H+44`)
    4. `pin_fc1.weight`     : `[H, H+56 -> H+64]` (insert 8 zero cols at col `H+44`)
    5. `slot_fc1.weight`    : `[H, H+56 -> H+64]` (insert 8 zero cols at col `H+44`)
    6. `net_fc1.weight`     : `[H, H+56+37 -> H+64+37]` (insert 8 zero cols at col `H+44`)
  AND because V4 widens `slot_target[6:8]` (`spacing_x, spacing_y`) ceiling from `8.0 -> 12.0` grids
  (`20.32mm -> 30.48mm`), `slot_fc2.weight[6:8]` and `slot_fc2.bias[6:8]` are rescaled by `8.0 / 12.0`
  so physical millimeter predictions at step 0 are strictly bit-identical (`max_abs_diff < 1e-6`)!
"""
from __future__ import annotations

import copy
from typing import Dict

import torch


def _insert_zero_columns(w: torch.Tensor, insert_at: int, n_cols: int) -> torch.Tensor:
    """Insert `n_cols` zero columns into 2D weight `[out, in]` at column index `insert_at`."""
    assert w.ndim == 2, f"Expected 2D weight, got shape {tuple(w.shape)}"
    assert 0 <= insert_at <= w.shape[1], f"insert_at={insert_at} out of range for shape {tuple(w.shape)}"
    zeros = torch.zeros((w.shape[0], n_cols), dtype=w.dtype, device=w.device)
    return torch.cat([w[:, :insert_at], zeros, w[:, insert_at:]], dim=1)


def expand_draft_v34_to_v35_ckpt(
    sd_v34: Dict[str, torch.Tensor],
    old_node_dim: int = 44,
    new_node_dim: int = 52,
    pin_side_dim: int = 12,
    old_max_grids: float = 8.0,
    new_max_grids: float = 12.0,
) -> Dict[str, torch.Tensor]:
    """Expand a Next6 `draft_v34` (`node_feat_dim=44`) state_dict into an exact step-0 equivalent `draft_v35` (`52`)."""
    delta = int(new_node_dim) - int(old_node_dim)
    if delta < 0:
        raise ValueError(f"Cannot shrink node_feat_dim from {old_node_dim} to {new_node_dim}")

    sd_out: Dict[str, torch.Tensor] = {}
    # Infer hidden_dim from input_proj.weight: [hidden_dim, old_node_dim + pin_side_dim]
    if "input_proj.weight" not in sd_v34:
        raise KeyError("Missing `input_proj.weight` in v34 state_dict")
    in_w = sd_v34["input_proj.weight"]
    hidden_dim = int(in_w.shape[0])
    expected_old_in = int(old_node_dim) + int(pin_side_dim)
    if int(in_w.shape[1]) != expected_old_in:
        raise ValueError(
            f"Unexpected input_proj.weight in_features={in_w.shape[1]}; expected {expected_old_in} "
            f"(old_node_dim={old_node_dim} + pin_side_dim={pin_side_dim})"
        )

    head_fc1_keys = (
        "block_fc1.weight",
        "flow_fc1.weight",
        "pin_fc1.weight",
        "slot_fc1.weight",
        "net_fc1.weight",
    )

    grid_scale = float(old_max_grids) / float(new_max_grids)
    for k, v in sd_v34.items():
        if delta > 0 and k == "input_proj.weight":
            sd_out[k] = _insert_zero_columns(v.clone(), insert_at=old_node_dim, n_cols=delta)
        elif delta > 0 and k in head_fc1_keys:
            # In hx = [h (0:H), node_feats (H:H+44), pin_side_feats (H+44:H+56), (net extra...)]
            sd_out[k] = _insert_zero_columns(v.clone(), insert_at=hidden_dim + old_node_dim, n_cols=delta)
        elif k == "slot_fc2.weight" and abs(grid_scale - 1.0) > 1e-9:
            w = v.clone()
            assert w.shape[0] >= 8, f"Expected slot_fc2 out_features >= 8, got {w.shape}"
            w[6:8] = w[6:8] * grid_scale
            sd_out[k] = w
        elif k == "slot_fc2.bias" and abs(grid_scale - 1.0) > 1e-9:
            b = v.clone()
            assert b.shape[0] >= 8, f"Expected slot_fc2 bias len >= 8, got {b.shape}"
            b[6:8] = b[6:8] * grid_scale
            sd_out[k] = b
        else:
            sd_out[k] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)

    return sd_out
