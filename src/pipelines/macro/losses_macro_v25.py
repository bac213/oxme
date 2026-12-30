"""Macro v2.5 (`macro_v25_3cad`) Model Wrapper & Patched Physics Losses (`M-P0-1/2/3`).

Strictly isolated under `next5_upgrade/macro/` — does NOT modify `tools/pcb-macro-lab/`,
`packages/`, `release/`, or `next4_colab/`.

Key Guarantees & Historical Audit (`SCRATCH_AUDIT_MACRO_MICRO.md`) Patches:
1. `[M-P0-1]` `BoardFlowHGv21CompactSchV25`:
   - Fixes the hardcoded `with torch.no_grad():` bug at `model_v21_compact.py:222` via
     `with torch.set_grad_enabled((not self.freeze_backbone) and torch.is_grad_enabled()):`
   - Supports strict 2-stage decoupled training (`set_train_stage("base_only")` vs
     `set_train_stage("adapter_only")`) with 0.00e+00 base weight drift in Stage 2,
     exact `has_sch=0` bit-parity, and 100% unchanged Opset-17 ONNX contract.
2. `[M-P0-2]` `poseV2_eq` Physics & `rot50_priormix`:
   - `compute_c2_symmetry_pose_loss` (`C_2` 180-deg symmetry-aware loss on 2-pin R/C/L/FB passives,
     `c2_tiebreak_w=0.25`) replacing plain 8-class CE.
   - `0.25 * L_pad_align`: training-only differentiable 8-pose pad-to-net-centroid alignment loss
     computed from `q_pred.detach()` & `pad_local_q` (zero ONNX change!).
   - `augment_board_v25(..., rot_prob=0.50)` (`rot50_priormix` + 25% partial-lock + decoupled `shuf_rng`).
3. `[M-P0-3]` Decoupling Spring + Area-Scaled Density + Capped/Degree-Normalized Rect Overlap:
   - `0.40 * L_decoup`: differentiable pin-to-pin decoupling spring on `decoup_pairs`
     (`ReLU(dist_q - max(3.5/D, 0.6*(max(hw_c,hh_c)+min(hw_ic,hh_ic))))`).
   - `L_dens_8x8`: per-board scaled by area utilization `util_b = clamp(sum(A_i)/A_usable_b, 0.25, 1.0)`.
   - `L_rect_ov`: per-pair `ov_area / (min(A_i,A_j)+1e-5)` capped to `[0, 1]` and contact-degree
     normalized by `1 / sqrt(deg_ov_i * deg_ov_j)`.
   - Two-phase schedule keeps Phase-2 `lam_q >= 0.75` (`0.95 -> 0.75`).
   - Verifies `COMP_CAT_TO_IDX["CONN"] == 7` against `extract_macro_dataset.py`.
"""

from __future__ import annotations

import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_macro_lab_on_path(macro_lab_dir: Optional[Path] = None) -> Path:
    """Resolve and add `pcb-macro-lab` (plus `v2_exp` & `v21_closure`) to `sys.path`."""
    candidates: List[Path] = []
    if macro_lab_dir is not None:
        candidates.append(Path(macro_lab_dir))
    env_dir = os.environ.get("PCB_MACRO_LAB_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    here = Path(__file__).resolve()
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "core" / "macro")
    if len(here.parents) > 5:
        candidates.append(here.parents[5] / "pcb-macro-lab")
    candidates.extend([
        here.parent.parent / "pcb-macro-lab",
        here.parent.parent.parent / "pcb-macro-lab",
        Path.cwd() / "pcb-macro-lab",
        Path("/content/pcb-macro-lab"),
        Path("/content/work/pcb-macro-lab"),
    ])

    resolved: Optional[Path] = None
    for cand in candidates:
        if (cand / "src" / "model_boardflow_hg.py").is_file() and (
            cand / "v21_closure" / "model_v21_compact.py"
        ).is_file():
            resolved = cand.resolve()
            break

    if resolved is None:
        raise FileNotFoundError(
            "Could not locate `pcb-macro-lab`. Pass `--macro-lab-dir` or set `PCB_MACRO_LAB_DIR`."
        )

    for p in (str(resolved / "v21_closure"), str(resolved / "v2_exp"), str(resolved)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    if "src" in sys.modules:
        src_file = getattr(sys.modules["src"], "__file__", "") or ""
        src_path = list(getattr(sys.modules["src"], "__path__", []))
        in_macro = any(str(resolved) in str(x) for x in ([src_file] + src_path))
        if not in_macro:
            for mod in list(sys.modules):
                if mod == "src" or mod.startswith("src."):
                    del sys.modules[mod]

    return resolved


# Resolve `pcb-macro-lab` imports on module load (NEVER touches CUDA_VISIBLE_DEVICES!)
MACRO_LAB_ROOT = ensure_macro_lab_on_path()

def _load_comp_cat_to_idx() -> Dict[str, int]:
    """Load `COMP_CAT_TO_IDX` directly from `pcb-gnn-lab/src/schema.py` (Linux-safe; avoids Windows paths in extract_macro_dataset.py)."""
    import importlib.util as _ilu
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "core" / "sense" / "src" / "schema.py",       # Local E:\oxme\src\core\sense\src\schema.py
        here.parents[2] / "pcb-gnn-lab" / "src" / "schema.py",          # Colab /content/next5/pcb-gnn-lab/src/schema.py
        MACRO_LAB_ROOT.parent / "sense" / "src" / "schema.py",
        MACRO_LAB_ROOT.parent / "pcb-gnn-lab" / "src" / "schema.py",
        Path("/content/next5/pcb-gnn-lab/src/schema.py"),
    ]
    for sp in candidates:
        if sp.is_file():
            spec = _ilu.spec_from_file_location("_macro_v25_gnn_schema", str(sp))
            if spec is not None and spec.loader is not None:
                mod = _ilu.module_from_spec(spec)
                sys.modules["_macro_v25_gnn_schema"] = mod
                spec.loader.exec_module(mod)
                return dict(mod.COMP_CAT_TO_IDX)
    raise FileNotFoundError(f"Could not locate pcb-gnn-lab/src/schema.py in {candidates}")


COMP_CAT_TO_IDX = _load_comp_cat_to_idx()
from src.model_boardflow_hg import BoardFlowHG, NET_CLASS_GND, scatter_add_2d  # noqa: E402
from src.train_and_eval_boardflow import (  # noqa: E402
    _compose_rot90_pose,
    _rot90_xy,
    apply_pose_batch_vec,
    apply_shuffled_sch,
    apply_soft_pose_offsets,
    collate_macro_batch,
)
from v2_exp.run_v2_ablation import compute_sch_aux_loss  # noqa: E402
from v21_closure.model_v21_compact import (  # noqa: E402
    BoardFlowHGv21CompactSch,
    BoardFlowHGv21OnnxWrapper,
    export_v21_compact_onnx,
)

# Assert Xv[:, 7] == CONN column index against extractor schema (`SCRATCH_AUDIT_MACRO_MICRO.md` §3.1)
assert COMP_CAT_TO_IDX.get("CONN") == 7, f"Expected CONN at Xv[:, 7], got {COMP_CAT_TO_IDX}"


# ---------------------------------------------------------------------------
# 1. Fixed BoardFlowHGv21CompactSch Subclass (Zero ONNX / State-Dict Drift)
# ---------------------------------------------------------------------------

class BoardFlowHGv21CompactSchV25(BoardFlowHGv21CompactSch):
    """BoardFlow-HG v2.1 Compact Sch fixing `model_v21_compact.py:222` `no_grad()` bug.

    Preserves 100% identical state_dict keys, forward math, `has_sch=0` bit-exact parity,
    and Opset-17 ONNX contract (`BoardFlowHGv21OnnxWrapper`).
    """

    def set_freeze_backbone(self, freeze: bool) -> None:
        self.freeze_backbone = bool(freeze)
        for p in self.base_model.parameters():
            p.requires_grad_(not self.freeze_backbone)
        if self.freeze_backbone:
            self.base_model.eval()
        elif self.training:
            self.base_model.train()

    def set_train_stage(self, stage: str) -> None:
        """Configure strict 2-stage decoupled training (`base_only` or `adapter_only`)."""
        self.zero_grad(set_to_none=True)
        if stage == "base_only":
            self.freeze_backbone = False
            for n, p in self.named_parameters():
                p.requires_grad_(n.startswith("base_model."))
            if self.training:
                self.base_model.train()
        elif stage == "adapter_only":
            self.freeze_backbone = True
            for n, p in self.named_parameters():
                p.requires_grad_(not n.startswith("base_model."))
            self.base_model.eval()
        else:
            raise ValueError(f"Unknown decoupled stage: {stage!r} (expected 'base_only' or 'adapter_only')")

    def forward(
        self,
        Xv: torch.Tensor, Xu: torch.Tensor, Xp: torch.Tensor, b: torch.Tensor,
        pad_comp: torch.Tensor, pad_net: torch.Tensor, pad_role: torch.Tensor, pad_to_nc: torch.Tensor,
        nc_comp: torch.Tensor, nc_net: torch.Tensor, nc_to_nm: torch.Tensor, nm_net: torch.Tensor,
        nc_same_mod_cnt: torch.Tensor, net_type: torch.Tensor,
        net_deg_pad: torch.Tensor, net_deg_comp: torch.Tensor, net_deg_mod: torch.Tensor,
        group: torch.Tensor, mod_board_id: torch.Tensor, node_board_id: torch.Tensor,
        lock_mask: torch.Tensor, q_lock: torch.Tensor, pose_lock: torch.Tensor,
        Xs: torch.Tensor, sch_valid: torch.Tensor, sch_q: torch.Tensor,
        sch_edge_index: torch.Tensor, sch_edge_attr: torch.Tensor, has_sch: torch.Tensor,
        force_drop_sch: bool = False,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = b.size(0)
        # FIX for model_v21_compact.py:222 hardcoded `with torch.no_grad():`!
        with torch.set_grad_enabled((not self.freeze_backbone) and torch.is_grad_enabled()):
            base_out = self.base_model(
                Xv=Xv, Xu=Xu, Xp=Xp, b=b,
                pad_comp=pad_comp, pad_net=pad_net, pad_role=pad_role, pad_to_nc=pad_to_nc,
                nc_comp=nc_comp, nc_net=nc_net, nc_to_nm=nc_to_nm, nm_net=nm_net,
                nc_same_mod_cnt=nc_same_mod_cnt, net_type=net_type,
                net_deg_pad=net_deg_pad, net_deg_comp=net_deg_comp, net_deg_mod=net_deg_mod,
                group=group, mod_board_id=mod_board_id, node_board_id=node_board_id,
                lock_mask=lock_mask, q_lock=q_lock, pose_lock=pose_lock,
                force_drop_sch=True, return_diags=False,
            )

        q_base = base_out["q_pred"]
        pose_base = base_out["pose_logits"]
        halo_base = base_out["halo_log_pred"]
        h_base = base_out["h_node"]

        # Fast bit-identical path during Stage A1/B1 (`force_drop_sch=True, return_aux=False`):
        # Exercises the fixed `set_grad_enabled(...)` block above while skipping unused adapter ops!
        # (ONNX export calls `force_drop_sch=False`, so exported graph is 100% untouched.)
        if force_drop_sch and not return_aux:
            return {
                "q_pred": q_base,
                "pose_logits": pose_base,
                "halo_log_pred": halo_base,
                "h_node": h_base,
            }

        if force_drop_sch:
            keep_b = torch.zeros((B, 1), dtype=h_base.dtype, device=h_base.device)
        else:
            has_sch_b = has_sch.to(torch.bool).view(B, 1)
            if self.training and self.sch_dropout > 0.0:
                keep_b = ((torch.rand((B, 1), device=h_base.device) >= self.sch_dropout) & has_sch_b).to(h_base.dtype)
            else:
                keep_b = has_sch_b.to(h_base.dtype)

        keep_node = keep_b[node_board_id] * sch_q.view(-1, 1).to(h_base.dtype)

        z_sch = self.sch_enc(Xs, sch_valid.view(-1, 1), sch_edge_index, sch_edge_attr)
        m_sch, q_pull = self.cross_prop(h_base, q_base, z_sch, sch_valid.view(-1, 1), sch_edge_index, sch_edge_attr)

        q_cat_g = torch.cat([h_base, m_sch, q_pull], dim=-1)
        q_cat_p = torch.cat([m_sch, q_pull], dim=-1)
        delta_q = keep_node * torch.sigmoid(self.w_gate_q(q_cat_g)) * self.w_proj_q(q_cat_p)
        lk_f = lock_mask.to(torch.bool)
        q_pred = torch.where(lk_f.unsqueeze(-1), q_lock, torch.clamp(q_base + delta_q, -0.65, 0.65))

        delta_hl = keep_node * torch.sigmoid(self.w_gate_hl(torch.cat([h_base, m_sch], dim=-1))) * self.w_proj_hl(m_sch)
        halo_log_pred = torch.clamp(halo_base + delta_hl, min=0.0)

        out: Dict[str, torch.Tensor] = {
            "q_pred": q_pred,
            "pose_logits": pose_base,
            "halo_log_pred": halo_log_pred,
            "h_node": h_base,
        }
        if return_aux:
            out["z_sch"] = z_sch
            out["aux_prox_emb"] = F.normalize(self.sch_enc.aux_prox_proj(z_sch), dim=-1)
            out["aux_order_score"] = self.sch_enc.aux_order_head(z_sch).squeeze(-1)
            out["keep_node"] = keep_node.squeeze(-1)
        return out


def build_v25_model_from_parent(
    parent_ckpt: Path,
    device: torch.device,
    sch_dropout: float = 0.30,
    freeze_backbone: bool = False,
) -> BoardFlowHGv21CompactSchV25:
    """Instantiate `BoardFlowHGv21CompactSchV25` directly from `ckpt_armB_v21_compact.pt`."""
    ck = torch.load(parent_ckpt, map_location="cpu", weights_only=True)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    h_dim = int(sd["base_model.enc_v.0.weight"].shape[0])
    p_dim = int(sd["base_model.enc_p.0.weight"].shape[0])
    n_layers = max(int(k.split(".")[2]) for k in sd if k.startswith("base_model.layers.")) + 1
    sch_dim = int(sd["sch_enc.in_mlp.0.weight"].shape[0])
    edge_hidden = int(sd["cross_prop.proj_in.0.weight"].shape[0])

    base_model = BoardFlowHG(
        hidden_dim=h_dim,
        pin_dim=p_dim,
        num_layers=n_layers,
        agg_mode="hier_bounded",
        use_sch=False,
    )
    model = BoardFlowHGv21CompactSchV25(
        base_model=base_model,
        sch_dim=sch_dim,
        edge_hidden=edge_hidden,
        sch_dropout=sch_dropout,
        freeze_backbone=freeze_backbone,
    )
    model.load_state_dict(sd, strict=True)
    model.set_freeze_backbone(freeze_backbone)
    return model.to(device)


def build_v25_model_scratch(
    device: torch.device,
    hidden_dim: int = 128,
    pin_dim: int = 32,
    num_layers: int = 4,
    sch_dim: int = 32,
    edge_hidden: int = 64,
    sch_dropout: float = 0.30,
    freeze_backbone: bool = False,
) -> BoardFlowHGv21CompactSchV25:
    """Instantiate random-init Track B `BoardFlowHG(128, 32, 4)` + `BoardFlowHGv21CompactSchV25(32, 64)`."""
    base_model = BoardFlowHG(
        hidden_dim=hidden_dim,
        pin_dim=pin_dim,
        num_layers=num_layers,
        agg_mode="hier_bounded",
        use_sch=False,
    )
    model = BoardFlowHGv21CompactSchV25(
        base_model=base_model,
        sch_dim=sch_dim,
        edge_hidden=edge_hidden,
        sch_dropout=sch_dropout,
        freeze_backbone=freeze_backbone,
    )
    model.set_freeze_backbone(freeze_backbone)
    return model.to(device)


# ---------------------------------------------------------------------------
# 2. `rot50_priormix` Augmentation & Decoupling-Aware Collation
# ---------------------------------------------------------------------------

def augment_board_v25(
    board: Dict[str, Any],
    aug_rng: random.Random,
    rot_prob: float = 0.50,
    partial_lock_prob: float = 0.25,
    shuffle_sch: bool = False,
    shuf_rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """`rot50_priormix` augmentation (`SCRATCH_AUDIT_MACRO_MICRO.md` [M-P0-2]) + decoupled `shuf_rng`.

    With `rot_prob=0.50`, 50% of samples remain canonical (`k=0`) and 50% receive a uniform
    90-deg C4 rotation (exact match to `poseV2_priormix_rot50` in `run_v2_ablation.py:711`),
    preventing `rot100`'s canonical-prior erasure while retaining rotation equivariance.
    """
    k = aug_rng.randint(0, 3) if aug_rng.random() < rot_prob else 0

    out = dict(board)
    Xv = board["Xv"].clone()
    Xp = board["Xp"].clone()
    b = board["b"].clone()
    q_lock = board["q_lock"].clone()
    pose_lock = board["pose_lock"].clone()
    lock_mask = board["lock_mask"].clone()
    Y_q = board["Y_q"].clone()
    Y_pose = board["Y_pose"].clone()

    if k != 0:
        Y_q = _rot90_xy(Y_q, k)
        Y_pose = _compose_rot90_pose(Y_pose, k)
        q_lock = _rot90_xy(q_lock, k)
        pose_lock = _compose_rot90_pose(pose_lock, k)
        lk = lock_mask > 0.5
        if lk.any():
            Xv[lk, 19:21] = q_lock[lk]
            Xv[lk, 21:23] = _rot90_xy(Xv[lk, 21:23], k)
            Xv[lk, 24:26] = _rot90_xy(Xv[lk, 24:26], k)
        plk = Xp[:, 13] > 0.5
        if plk.any():
            Xp[plk, 14:16] = _rot90_xy(Xp[plk, 14:16], k)
        grid = b[0, :64].view(8, 8)
        b[0, :64] = torch.rot90(grid, k=k, dims=(1, 0)).reshape(64)
        if k in (1, 3):
            wd, hd = b[0, 64].clone(), b[0, 65].clone()
            b[0, 64], b[0, 65] = hd, wd

    if partial_lock_prob > 0.0 and aug_rng.random() < partial_lock_prob:
        mov_idx = (lock_mask < 0.5).nonzero(as_tuple=False).view(-1)
        if mov_idx.numel() >= 8:
            n_extra = max(1, int(0.15 * mov_idx.numel()))
            # Deterministic sample using aug_rng (keeps decoupled RNG streams reproducible)
            chosen = aug_rng.sample(range(int(mov_idx.numel())), n_extra)
            extra = mov_idx[torch.tensor(chosen, dtype=torch.long)]
            lock_mask[extra] = 1.0
            q_lock[extra] = Y_q[extra]
            pose_lock[extra] = Y_pose[extra]
            Xv[extra, 18] = 1.0
            Xv[extra, 19:21] = Y_q[extra]
            ang = (Y_pose[extra] & 3).float() * (math.pi * 0.5)
            Xv[extra, 21] = torch.cos(ang)
            Xv[extra, 22] = torch.sin(ang)
            Xv[extra, 23] = ((Y_pose[extra] & 4) > 0).float()
            pad_c = board["pad_comp"]
            new_plk = lock_mask[pad_c] > 0.5
            if new_plk.any():
                Xp[new_plk, 13] = 1.0
                p_off = apply_pose_batch_vec(board["pad_local_q"][new_plk], Y_pose[pad_c[new_plk]])
                Xp[new_plk, 14:16] = Y_q[pad_c[new_plk]] + p_off
            b[0, 70] = float(lock_mask.mean().item())

    out["Xv"] = Xv
    out["Xp"] = Xp
    out["b"] = b
    out["lock_mask"] = lock_mask
    out["q_lock"] = q_lock
    out["pose_lock"] = pose_lock
    out["Y_q"] = Y_q
    out["Y_pose"] = Y_pose
    out["k_aug"] = k

    if shuffle_sch and board["has_sch"].item() > 0.5:
        sr = shuf_rng if shuf_rng is not None else aug_rng
        out = apply_shuffled_sch(out, seed=sr.randint(0, 2**31 - 1))
    return out


def collate_macro_batch_v25(boards: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    """Collate macro batch + attach `board_D` and pin-level `decoup_pairs` tensors for `L_decoup`."""
    batch = collate_macro_batch(boards, device=device)

    d_list: List[float] = []
    dp_pair_id: List[int] = []
    dp_cap_pad: List[int] = []
    dp_ic_pad: List[int] = []
    dp_cap_comp: List[int] = []
    dp_ic_comp: List[int] = []
    dp_board_id: List[int] = []

    v_off = 0
    p_off = 0
    pair_cursor = 0

    for bi, bd in enumerate(boards):
        V = int(bd["V"])
        P = int(bd["pad_comp"].numel())
        d_list.append(float(bd["meta"]["D_mm"]))

        dp = bd.get("decoup_pairs")
        if dp is not None and dp.numel() > 0:
            pc_np = bd["pad_comp"].numpy()
            pn_np = bd["pad_net"].numpy()
            cn_to_pads: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for pidx in range(P):
                cn_to_pads[(int(pc_np[pidx]), int(pn_np[pidx]))].append(pidx + p_off)

            for cap_i, ic_i, u_pwr in dp.numpy():
                cap_pads = cn_to_pads.get((int(cap_i), int(u_pwr)))
                ic_pads = cn_to_pads.get((int(ic_i), int(u_pwr)))
                if cap_pads and ic_pads:
                    c_pad = cap_pads[0]
                    for ic_p in ic_pads:
                        dp_pair_id.append(pair_cursor)
                        dp_cap_pad.append(c_pad)
                        dp_ic_pad.append(ic_p)
                    dp_cap_comp.append(int(cap_i) + v_off)
                    dp_ic_comp.append(int(ic_i) + v_off)
                    dp_board_id.append(bi)
                    pair_cursor += 1

        v_off += V
        p_off += P

    batch["board_D"] = torch.tensor(d_list, dtype=torch.float32, device=device)
    batch["dp_num_pairs"] = pair_cursor
    batch["dp_pair_id"] = torch.tensor(dp_pair_id, dtype=torch.long, device=device)
    batch["dp_cap_pad"] = torch.tensor(dp_cap_pad, dtype=torch.long, device=device)
    batch["dp_ic_pad"] = torch.tensor(dp_ic_pad, dtype=torch.long, device=device)
    batch["dp_cap_comp"] = torch.tensor(dp_cap_comp, dtype=torch.long, device=device)
    batch["dp_ic_comp"] = torch.tensor(dp_ic_comp, dtype=torch.long, device=device)
    batch["dp_board_id"] = torch.tensor(dp_board_id, dtype=torch.long, device=device)
    return batch


# ---------------------------------------------------------------------------
# 3. `poseV2_eq` Physics: C_2 Symmetry Loss + 8-Pose Pad-Alignment Loss (`[M-P0-2]`)
# ---------------------------------------------------------------------------

def compute_sym2pin_mask(Xv: torch.Tensor) -> torch.Tensor:
    """Identify symmetric 2-pin unpolarized passives (R/C/L/FB with pin_count <= 2).
    Mirrors `PadAwarePoseV2Head.compute_sym2pin_mask` (`model_boardflow_v2.py:448-453`).
    """
    is_rclf = (Xv[:, 1] + Xv[:, 2] + Xv[:, 3] + Xv[:, 4]) > 0.5
    is_2pin = Xv[:, 15] <= (math.log1p(2.0) / 5.0 + 1e-3)
    return is_rclf & is_2pin


def compute_c2_symmetry_pose_loss(
    pose_logits: torch.Tensor,
    Y_pose: torch.Tensor,
    Xv: torch.Tensor,
    mov_mask: torch.Tensor,
    c2_tiebreak_w: float = 0.25,
) -> torch.Tensor:
    """`C_2` 180-deg symmetry-aware pose loss (`model_boardflow_v2.py:524-553`)."""
    if not mov_mask.any():
        return pose_logits.new_tensor(0.0)
    logits = pose_logits[mov_mask]
    y = Y_pose[mov_mask]
    sym = compute_sym2pin_mask(Xv)[mov_mask]

    ce_exact = F.cross_entropy(logits, y, reduction="none")
    if sym.any():
        log_p = F.log_softmax(logits[sym], dim=-1)
        y_s = y[sym]
        y_180 = y_s ^ 2  # Flip rotation by 180 deg keeping top/bottom side bit unchanged
        lp0 = log_p.gather(1, y_s.unsqueeze(1)).squeeze(1)
        lp1 = log_p.gather(1, y_180.unsqueeze(1)).squeeze(1)
        c2_nll = -torch.logaddexp(lp0, lp1)
        loss_vec = ce_exact.clone()
        loss_vec[sym] = (1.0 - c2_tiebreak_w) * c2_nll + c2_tiebreak_w * ce_exact[sym]
        return loss_vec.mean()
    return ce_exact.mean()


def compute_pad_alignment_features_v25(
    q_pred_det: torch.Tensor,   # [V, 2] detached
    pad_comp: torch.Tensor,     # [P]
    pad_net: torch.Tensor,      # [P]
    pad_local_q: torch.Tensor,  # [P, 2]
    net_type: torch.Tensor,     # [U]
    net_deg_comp: torch.Tensor, # [U]
    U: int,
) -> torch.Tensor:
    """Compute exact 8-pose pad-to-net-centroid alignment scores `[V, 8]` from `q_pred.detach()`.
    Mirrors `PadAwarePoseV2Head.compute_pad_alignment_features` (`model_boardflow_v2.py:456-496`).
    """
    V = q_pred_det.size(0)
    valid_p = (net_type[pad_net] != NET_CLASS_GND) & (net_deg_comp[pad_net] >= 2) & (net_deg_comp[pad_net] <= 32)
    vf = valid_p.to(q_pred_det.dtype).unsqueeze(1)
    net_sum = scatter_add_2d(q_pred_det[pad_comp] * vf, pad_net, U)
    net_cnt = scatter_add_2d(vf, pad_net, U).clamp(min=1.0)

    cnt_p = net_cnt[pad_net]
    other_cent = (net_sum[pad_net] - q_pred_det[pad_comp]) / (cnt_p - 1.0).clamp(min=1.0)
    dir_vec = other_cent - q_pred_det[pad_comp]
    dir_norm = torch.sqrt((dir_vec * dir_vec).sum(dim=-1, keepdim=True) + 1e-6)
    dir_unit = (dir_vec / dir_norm) * vf

    lx, ly = pad_local_q[:, 0], pad_local_q[:, 1]
    ox = torch.stack([lx, -ly, -lx, ly, -lx, -ly, lx, ly], dim=-1)  # [P, 8]
    oy = torch.stack([ly, lx, -ly, -lx, ly, -lx, -ly, lx], dim=-1)  # [P, 8]
    plen = torch.sqrt(lx * lx + ly * ly + 1e-8).unsqueeze(-1)
    dot_z = ((ox * dir_unit[:, 0:1] + oy * dir_unit[:, 1:2]) / plen) * vf  # [P, 8]
    p_cnt_v = scatter_add_2d(vf, pad_comp, V).clamp(min=1.0)
    return scatter_add_2d(dot_z, pad_comp, V) / p_cnt_v  # [V, 8]


# ---------------------------------------------------------------------------
# 4. Step-1 Backbone Gradient Verification Utility
# ---------------------------------------------------------------------------

def check_backbone_gradients(base_model: BoardFlowHG, assert_ok: bool = True) -> Dict[str, Any]:
    """Verify non-zero gradients on `base_model` after backward().

    In `BoardFlowHG`, the final layer's `z` update (`layers.{L-1}.phi_v2u/net_mlp/norm_u`)
    is structurally unused because only `h` feeds `head_q/head_pose/head_halo`.
    Every active layer MUST receive finite non-zero gradients!
    """
    last_idx = len(base_model.layers) - 1
    dead_prefixes = (
        f"layers.{last_idx}.phi_v2u.",
        f"layers.{last_idx}.net_mlp.",
        f"layers.{last_idx}.norm_u.",
    )
    optional_data_dependent = (".local_pwr_mlp.", ".pwr_gate.")

    active_total = 0
    nonzero_active = 0
    dead_last_layer = 0
    optional_zero: List[str] = []
    missing_core: List[str] = []
    nonfinite: List[str] = []
    sq_sum = 0.0
    abs_sum = 0.0
    elem_sum = 0

    for name, p in base_model.named_parameters():
        if not p.requires_grad or "sch_" in name:
            continue
        if name.startswith(dead_prefixes):
            dead_last_layer += 1
            continue
        active_total += 1
        if p.grad is None:
            if any(tag in name for tag in optional_data_dependent):
                optional_zero.append(name)
            else:
                missing_core.append(name)
            continue
        if not torch.isfinite(p.grad).all().item():
            nonfinite.append(name)
            continue
        g_abs = float(p.grad.abs().sum().item())
        if g_abs > 0.0:
            nonzero_active += 1
            sq_sum += float(p.grad.pow(2).sum().item())
            abs_sum += g_abs
            elem_sum += p.numel()
        else:
            if any(tag in name for tag in optional_data_dependent):
                optional_zero.append(name)
            else:
                missing_core.append(name)

    info = {
        "active_param_tensors": active_total,
        "nonzero_grad_tensors": nonzero_active,
        "dead_last_layer_net_tensors": dead_last_layer,
        "optional_zero_grad_tensors": optional_zero,
        "missing_core_grad_tensors": missing_core,
        "nonfinite_grad_tensors": nonfinite,
        "grad_l2_norm": float(sq_sum ** 0.5),
        "grad_mean_abs": float(abs_sum / max(elem_sum, 1)),
    }
    if assert_ok:
        if nonfinite:
            raise AssertionError(f"Non-finite gradients on base_model: {nonfinite[:5]}")
        if nonzero_active == 0 or missing_core:
            raise AssertionError(
                f"Backbone gradient check FAILED! nonzero={nonzero_active}/{active_total}, "
                f"missing_core={missing_core[:8]} (check freeze_backbone / no_grad bug!)"
            )
    return info


# ---------------------------------------------------------------------------
# 5. Two-Phase Curriculum Schedule (`[M-P0-3]`: `lam_q >= 0.75` floor!)
# ---------------------------------------------------------------------------

def get_macro_v25_schedule(epoch: int, total_epochs: int) -> Dict[str, float]:
    """MacroDiff+ two-phase loss weights with `[M-P0-3]` `lam_q >= 0.75` floor.

    - Phase 1 (first 40% of epochs): `lam_q=0.95`, `lam_wl=0.65`, `lam_phys: 0.20 -> 0.55`
    - Phase 2 (final 60% of epochs): `lam_q=0.75`, `lam_wl=0.45`, `lam_phys: 0.55 -> 1.00`
    """
    tot = max(1, int(total_epochs))
    ep = max(1, min(int(epoch), tot))
    phase1_end = int(0.40 * tot)

    if phase1_end > 0 and ep <= phase1_end:
        phase = 1
        prog = (ep - 1) / max(phase1_end - 1, 1)
        lam_q = 0.95
        lam_wl = 0.65
        lam_phys = 0.20 + (0.55 - 0.20) * prog
    else:
        phase = 2
        phase2_len = max(1, tot - phase1_end)
        prog = (ep - phase1_end) / phase2_len
        lam_q = 0.75
        lam_wl = 0.45
        lam_phys = 0.55 + (1.00 - 0.55) * prog

    return {
        "phase": float(phase),
        "lam_q": float(lam_q),
        "lam_wl": float(lam_wl),
        "lam_phys": float(lam_phys),
    }


# ---------------------------------------------------------------------------
# 6. Physics Loss Building Blocks (`compute_macro_loss_v25`)
# ---------------------------------------------------------------------------

def _net_wa_hpwl(
    xy: torch.Tensor,
    p_net_a: torch.Tensor,
    U: int,
    gamma: float = 0.03,
) -> torch.Tensor:
    """Numerically stable O(P) Weighted-Average (WA) smooth HPWL per net (`gamma_q=0.03`)."""
    idx2 = p_net_a.unsqueeze(1).expand(-1, 2)
    neg_inf = torch.full((U, 2), -1e4, dtype=xy.dtype, device=xy.device)
    pos_inf = torch.full((U, 2), 1e4, dtype=xy.dtype, device=xy.device)
    mx_d = neg_inf.scatter_reduce(0, idx2, xy.detach(), reduce="amax", include_self=False)
    mn_d = pos_inf.scatter_reduce(0, idx2, xy.detach(), reduce="amin", include_self=False)

    ep = torch.exp(((xy - mx_d[p_net_a]) / gamma).clamp(-40.0, 0.0))
    sp_den = scatter_add_2d(ep, p_net_a, U).clamp(min=1e-8)
    wa_max = scatter_add_2d(ep * xy, p_net_a, U) / sp_den

    en = torch.exp(((mn_d[p_net_a] - xy) / gamma).clamp(-40.0, 0.0))
    sn_den = scatter_add_2d(en, p_net_a, U).clamp(min=1e-8)
    wa_min = scatter_add_2d(en * xy, p_net_a, U) / sn_den

    return (wa_max - wa_min).clamp(min=0.0).sum(dim=-1)


def _build_overlap_pairs(
    q_pred: torch.Tensor,
    node_board_id: torch.Tensor,
    mov: torch.Tensor,
    B: int,
    exact_max_v: int = 128,
    knn_k: int = 16,
    sort_shifts: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast per-board unordered candidate pairs `(u, v)` with `u < v` and `mov[u] | mov[v]`."""
    device = q_pred.device
    q_det = q_pred.detach()
    counts = torch.bincount(node_board_id, minlength=B)
    offsets = torch.cumsum(counts, dim=0) - counts

    u_list: List[torch.Tensor] = []
    v_list: List[torch.Tensor] = []
    for b_idx in range(B):
        vb = int(counts[b_idx].item())
        if vb < 2:
            continue
        off = int(offsets[b_idx].item())
        if off + vb <= node_board_id.numel() and bool((node_board_id[off : off + vb] == b_idx).all().item()):
            b_nodes = torch.arange(off, off + vb, device=device, dtype=torch.long)
        else:
            b_nodes = (node_board_id == b_idx).nonzero(as_tuple=False).view(-1)
            vb = int(b_nodes.numel())
            if vb < 2:
                continue

        if vb <= exact_max_v:
            tri = torch.triu_indices(vb, vb, offset=1, device=device)
            lu, lv = tri[0], tri[1]
        else:
            qb = q_det[b_nodes]
            cand_u: List[torch.Tensor] = []
            cand_v: List[torch.Tensor] = []
            k_eff = min(knn_k + 1, vb)
            dmat = torch.cdist(qb, qb, p=2.0)
            nn_idx = torch.topk(dmat, k=k_eff, dim=-1, largest=False).indices
            src_idx = torch.arange(vb, device=device).unsqueeze(1).expand_as(nn_idx)
            cand_u.append(src_idx.reshape(-1))
            cand_v.append(nn_idx.reshape(-1))

            for ax in (0, 1):
                ord_ax = torch.argsort(qb[:, ax])
                max_sh = min(sort_shifts, vb - 1)
                for sh in range(1, max_sh + 1):
                    cand_u.append(ord_ax[:-sh])
                    cand_v.append(ord_ax[sh:])

            cu = torch.cat(cand_u, dim=0)
            cv = torch.cat(cand_v, dim=0)
            valid = cu != cv
            cu, cv = cu[valid], cv[valid]
            u_min = torch.minimum(cu, cv)
            v_max = torch.maximum(cu, cv)
            uniq = torch.unique(u_min * vb + v_max)
            lu = torch.div(uniq, vb, rounding_mode="floor")
            lv = uniq % vb

        gu = b_nodes[lu]
        gv = b_nodes[lv]
        has_mov = mov[gu] | mov[gv]
        if has_mov.any():
            u_list.append(gu[has_mov])
            v_list.append(gv[has_mov])

    if not u_list:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty
    return torch.cat(u_list, dim=0), torch.cat(v_list, dim=0)


_GRID_U = (torch.arange(8, dtype=torch.float32) + 0.5) / 8.0 - 0.5
_GRID_UY, _GRID_UX = torch.meshgrid(_GRID_U, _GRID_U, indexing="ij")
_GRID_UX_FLAT = _GRID_UX.reshape(64)
_GRID_UY_FLAT = _GRID_UY.reshape(64)


def compute_macro_loss_v25(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    epoch: int = 1,
    total_epochs: int = 18,
    include_sch_aux: bool = True,
    gamma_q: float = 0.03,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Patched Macro v2.5 Physics-Guided Loss (`UPGRADE_PLAN_VNEXT.md` §1.2 + `SCRATCH_AUDIT_MACRO_MICRO.md` M-P0-2/3)."""
    q_pred = out["q_pred"].float()
    pose_logits = out["pose_logits"].float()
    halo_log_pred = out["halo_log_pred"].float()
    device = q_pred.device
    V = int(q_pred.size(0))
    zero = q_pred.new_tensor(0.0)

    sched = get_macro_v25_schedule(epoch=epoch, total_epochs=total_epochs)
    lam_q = sched["lam_q"]
    lam_wl = sched["lam_wl"]
    lam_phys = sched["lam_phys"]

    B = int(batch["B"])
    nb = batch["node_board_id"]
    mov = batch["lock_mask"] < 0.5
    mov_f = mov.float()
    n_mov = mov_f.sum().clamp(min=1.0)
    Xv = batch["Xv"].float()
    Y_q = batch["Y_q"].float()
    Y_pose = batch["Y_pose"]

    if "board_D" in batch:
        board_D = batch["board_D"].to(device=device, dtype=torch.float32).clamp(min=1.0)
    else:
        board_D = torch.exp(batch["b"][:, 66].float() * 6.0).clamp(min=1.0)
    board_wd = batch["board_wd"].float().clamp(min=1e-3)
    board_hd = batch["board_hd"].float().clamp(min=1e-3)
    half_w = 0.5 * board_wd[nb]
    half_h = 0.5 * board_hd[nb]

    pose_probs = F.softmax(pose_logits, dim=-1)  # [V, 8]

    # ------------------------------------------------------------------
    # Term 1: Point-Estimate Huber + `C_2` Pose + 8-Pose Pad-Alignment + Halo + Relative Geometry
    # ------------------------------------------------------------------
    if mov.any():
        l_q = F.huber_loss(q_pred[mov], Y_q[mov], delta=0.05)
        # [M-P0-2] C_2 180-deg symmetry-aware pose loss (replaces plain 8-class CE!)
        l_pose_c2 = compute_c2_symmetry_pose_loss(pose_logits, Y_pose, Xv, mov, c2_tiebreak_w=0.25)
        # [M-P0-2] Differentiable 8-pose pad-alignment auxiliary loss (q_pred.detach(), zero ONNX change!)
        align8 = compute_pad_alignment_features_v25(
            q_pred.detach(),
            batch["pad_comp"],
            batch["pad_net"],
            batch["pad_local_q"].float(),
            batch["net_type"],
            batch["net_deg_comp"],
            int(batch["Xu"].size(0)),
        )
        # Non-negative regret (max_z align8 - E_p[align8]): exact same grad w.r.t. pose_logits as -E_p[align8]
        best_align = align8[mov].max(dim=-1).values
        exp_align = (pose_probs[mov] * align8[mov]).sum(dim=-1)
        l_pad_align = (best_align - exp_align).mean()
    else:
        l_q = zero
        l_pose_c2 = zero
        l_pad_align = zero

    hm = batch["halo_mask"] > 0.5
    if hm.any():
        target_h = torch.log1p(batch["Y_halo"][hm].float().clamp(min=0.0))
        delta_h = target_h - halo_log_pred[hm]
        l_halo = torch.maximum(0.9 * delta_h, -0.1 * delta_h).mean()
    else:
        l_halo = zero

    non_gnd_net = (batch["net_type"] != NET_CLASS_GND) & (batch["net_deg_comp"] >= 2)
    pad_net = batch["pad_net"]
    pad_comp = batch["pad_comp"]
    p_active = non_gnd_net[pad_net]

    l_rel = zero
    if p_active.any():
        p_net_a = pad_net[p_active]
        p_comp_a = pad_comp[p_active]
        order_n = torch.argsort(p_net_a)
        sn = p_net_a[order_n]
        sc = p_comp_a[order_n]
        rel_terms: List[torch.Tensor] = []
        for shift in (1, 2):
            if sn.numel() <= shift:
                break
            same_net = (sn[:-shift] == sn[shift:]) & (sc[:-shift] != sc[shift:])
            if same_net.any():
                u_i = sc[:-shift][same_net]
                u_j = sc[shift:][same_net]
                n_id = sn[:-shift][same_net]
                w_pair = (1.0 / batch["net_deg_comp"][n_id].float().clamp(min=2.0)) * batch["Xu"][n_id, 9].float().clamp(min=0.1)
                dv_pred = q_pred[u_j] - q_pred[u_i]
                dv_gt = Y_q[u_j] - Y_q[u_i]
                d_pred = torch.sqrt((dv_pred * dv_pred).sum(dim=-1) + 1e-6)
                d_gt = torch.sqrt((dv_gt * dv_gt).sum(dim=-1) + 1e-6)
                err_vec = F.smooth_l1_loss(dv_pred, dv_gt, beta=0.05, reduction="none").sum(dim=-1)
                err_len = F.smooth_l1_loss(d_pred, d_gt, beta=0.05, reduction="none")
                rel_terms.append(((err_vec + err_len) * w_pair).sum() / w_pair.sum().clamp(min=1e-6))
        if rel_terms:
            l_rel = torch.stack(rel_terms).mean()

    # ------------------------------------------------------------------
    # Term 2: Smooth Differentiable Weighted-Average HPWL (`gamma_q=0.03`)
    # ------------------------------------------------------------------
    l_wa_hpwl = zero
    if p_active.any():
        p_net_a = pad_net[p_active]
        p_comp_a = pad_comp[p_active]
        pad_lq_a = batch["pad_local_q"][p_active].float()
        p_off_pred = apply_soft_pose_offsets(pad_lq_a, pose_probs[p_comp_a])
        p_xy_pred = q_pred[p_comp_a] + p_off_pred

        p_off_gt = apply_pose_batch_vec(pad_lq_a, Y_pose[p_comp_a])
        p_xy_gt = Y_q[p_comp_a] + p_off_gt

        U = int(batch["Xu"].size(0))
        wl_pred = _net_wa_hpwl(p_xy_pred, p_net_a, U, gamma=gamma_q)[non_gnd_net]
        wl_gt = _net_wa_hpwl(p_xy_gt, p_net_a, U, gamma=gamma_q)[non_gnd_net].detach()
        prio = batch["Xu"][non_gnd_net, 9].float().clamp(min=0.1)
        wl_err = F.smooth_l1_loss(wl_pred, wl_gt, beta=0.04, reduction="none") + 0.50 * F.relu(wl_pred - wl_gt)
        l_wa_hpwl = (wl_err * prio).sum() / prio.sum().clamp(min=1.0)

    # ------------------------------------------------------------------
    # Shared Soft-Pose Box Geometry (Used by Rect Overlap, Density, & Decoupling Spring)
    # ------------------------------------------------------------------
    p_odd = pose_probs[:, 1] + pose_probs[:, 3] + pose_probs[:, 5] + pose_probs[:, 7]
    p_bot = pose_probs[:, 4:].sum(dim=-1)
    p_top = 1.0 - p_bot
    w_i = batch["comp_size_q"][:, 0].float().clamp(min=1e-4)
    h_i = batch["comp_size_q"][:, 1].float().clamp(min=1e-4)
    hw_i = 0.5 * ((1.0 - p_odd) * w_i + p_odd * h_i)
    hh_i = 0.5 * ((1.0 - p_odd) * h_i + p_odd * w_i)
    c_b = 0.25 / board_D  # 0.25 mm clearance in normalized coordinates

    # ------------------------------------------------------------------
    # Term 3: `[M-P0-3]` Capped & Contact-Degree-Normalized Rectangular AABB Overlap
    # ------------------------------------------------------------------
    u_ov, v_ov = _build_overlap_pairs(q_pred, nb, mov, B=B)
    if u_ov.numel() > 0:
        eps = 1e-4
        dx = torch.sqrt((q_pred[u_ov, 0] - q_pred[v_ov, 0]).pow(2) + eps * eps)
        dy = torch.sqrt((q_pred[u_ov, 1] - q_pred[v_ov, 1]).pow(2) + eps * eps)
        c_pair = c_b[nb[u_ov]]
        ov_x = F.relu(hw_i[u_ov] + hw_i[v_ov] + c_pair - dx)
        ov_y = F.relu(hh_i[u_ov] + hh_i[v_ov] + c_pair - dy)
        ov_area = ov_x * ov_y
        area_u = 4.0 * hw_i[u_ov] * hh_i[u_ov]
        area_v = 4.0 * hw_i[v_ov] * hh_i[v_ov]
        # Cap normalized overlap ratio to [0, 1] & normalize by 1 / sqrt(deg_ov_i * deg_ov_j)
        ov_norm = (ov_area / (torch.minimum(area_u, area_v) + 1e-5)).clamp(0.0, 1.0)
        is_ov = ((ov_x.detach() > 0.0) & (ov_y.detach() > 0.0)).to(q_pred.dtype)
        deg_ov = torch.zeros(V, dtype=q_pred.dtype, device=device)
        deg_ov.scatter_add_(0, u_ov, is_ov)
        deg_ov.scatter_add_(0, v_ov, is_ov)
        deg_ov = deg_ov.clamp(min=1.0)
        deg_norm = 1.0 / torch.sqrt(deg_ov[u_ov] * deg_ov[v_ov])

        p_same = p_bot[u_ov] * p_bot[v_ov] + p_top[u_ov] * p_top[v_ov]
        pair_pen = p_same * deg_norm * (ov_norm + 2.0 * ov_area)
        l_rect_ov = pair_pen.sum() / n_mov
    else:
        l_rect_ov = zero

    # ------------------------------------------------------------------
    # Term 4: `[M-P0-3]` Area-Utilization Scaled 8x8 Gaussian Density Spreading + Void + OOB
    # ------------------------------------------------------------------
    ux = _GRID_UX_FLAT.to(device=device, dtype=torch.float32)
    uy = _GRID_UY_FLAT.to(device=device, dtype=torch.float32)
    gx = board_wd[:, None] * ux[None, :]
    gy = board_hd[:, None] * uy[None, :]
    sig_x = torch.maximum(board_wd / 8.0, 2.0 / board_D).clamp(min=1e-3)
    sig_y = torch.maximum(board_hd / 8.0, 2.0 / board_D).clamp(min=1e-3)

    dx_g = (q_pred[:, 0:1] - gx[nb]) / sig_x[nb].unsqueeze(1)
    dy_g = (q_pred[:, 1:2] - gy[nb]) / sig_y[nb].unsqueeze(1)
    K_ic = F.softmax(-0.5 * (dx_g * dx_g + dy_g * dy_g), dim=-1)

    c_node = c_b[nb]
    area_i = (2.0 * hw_i + c_node) * (2.0 * hh_i + c_node)
    occ_top = scatter_add_2d(K_ic * (p_top * area_i).unsqueeze(1), nb, B)
    occ_bot = scatter_add_2d(K_ic * (p_bot * area_i).unsqueeze(1), nb, B)

    grid8 = batch["b"][:, :64].float()
    A_cell_b = ((board_wd / 8.0) * (board_hd / 8.0)).clamp(min=1e-6)  # [B]
    A_cell = A_cell_b.unsqueeze(1)
    cap = 0.65 * grid8.clamp(min=0.05) * A_cell
    ex_top = F.relu(occ_top - cap) / A_cell
    ex_bot = F.relu(occ_bot - cap) / A_cell

    # Per-board utilization scaling `util_b = clamp(sum(A_i) / A_usable_b, 0.25, 1.0)`
    A_usable_b = (grid8.clamp(min=0.0).sum(dim=1) * A_cell_b).clamp(min=1e-4)
    sum_A_b = scatter_add_2d(area_i.detach().unsqueeze(1), nb, B).squeeze(1)
    util_b = (sum_A_b / A_usable_b).clamp(0.25, 1.0)
    l_dens_b = 0.5 * (ex_top.pow(2).mean(dim=1) + ex_bot.pow(2).mean(dim=1))
    l_dens = (util_b * l_dens_b).mean()

    is_void = (grid8 < 0.15).float()
    void_mass = (K_ic * is_void[nb]).sum(dim=-1)
    l_void = (void_mass * mov_f).sum() / n_mov

    oob_x = F.relu(q_pred[:, 0].abs() - half_w)
    oob_y = F.relu(q_pred[:, 1].abs() - half_h)
    l_oob = ((oob_x.pow(2) + oob_y.pow(2)) * mov_f).sum() / n_mov

    # ------------------------------------------------------------------
    # Term 4b: `[M-P0-3]` Differentiable Decoupling Spring (`0.40 * L_decoup`)
    # ------------------------------------------------------------------
    l_decoup = zero
    n_dp = int(batch.get("dp_num_pairs", 0))
    if n_dp > 0 and batch["dp_pair_id"].numel() > 0:
        dp_pid = batch["dp_pair_id"]
        dp_cp = batch["dp_cap_pad"]
        dp_ip = batch["dp_ic_pad"]
        pad_lq_all = batch["pad_local_q"].float()

        cap_c = pad_comp[dp_cp]
        ic_c = pad_comp[dp_ip]
        p_cap_xy = q_pred[cap_c] + apply_soft_pose_offsets(pad_lq_all[dp_cp], pose_probs[cap_c])
        p_ic_xy = q_pred[ic_c] + apply_soft_pose_offsets(pad_lq_all[dp_ip], pose_probs[ic_c])
        d_edges = torch.sqrt(((p_cap_xy - p_ic_xy).pow(2)).sum(dim=-1) + 1e-6)

        inf_dp = torch.full((n_dp,), 1e4, dtype=q_pred.dtype, device=device)
        min_d_q = inf_dp.scatter_reduce(0, dp_pid, d_edges, reduce="amin", include_self=False)

        dp_cc = batch["dp_cap_comp"]
        dp_ic = batch["dp_ic_comp"]
        dp_b = batch["dp_board_id"]
        d_tgt_q = torch.maximum(
            3.5 / board_D[dp_b],
            0.6 * (torch.maximum(hw_i[dp_cc], hh_i[dp_cc]) + torch.minimum(hw_i[dp_ic], hh_i[dp_ic])).detach(),
        )
        ex_dp = F.relu(min_d_q - d_tgt_q)
        l_decoup = (ex_dp + 2.0 * ex_dp.pow(2)).mean()

    # ------------------------------------------------------------------
    # Term 5: FlowPlace Board-Edge I/O Prior + Direct Schematic-Cluster Cohesion
    # ------------------------------------------------------------------
    is_io = mov & ((Xv[:, 7] > 0.5) | (Xv[:, 16] > 0.5))
    d_edge_gt = F.relu(torch.minimum(half_w - Y_q[:, 0].abs(), half_h - Y_q[:, 1].abs()))
    io_edge = is_io & (d_edge_gt <= 0.12)
    if io_edge.any():
        d_edge_pred = F.relu(
            torch.minimum(half_w[io_edge] - q_pred[io_edge, 0].abs(), half_h[io_edge] - q_pred[io_edge, 1].abs())
        )
        l_edge_io = (
            F.smooth_l1_loss(d_edge_pred, d_edge_gt[io_edge].detach(), beta=0.03)
            + 0.5 * F.relu(d_edge_pred - 0.12).pow(2).mean()
        )
    else:
        l_edge_io = zero

    l_sch_coh = zero
    l_sch_aux = zero
    if include_sch_aux and "keep_node" in out:
        keep = out["keep_node"] > 0.05
        e_idx = batch["sch_edge_index"]
        e_attr = batch["sch_edge_attr"].float()
        if e_idx.size(1) > 0 and keep.any():
            src = e_idx[0]
            dst = e_idx[1]
            clust_mask = (e_attr[:, 0] > 0.5) & keep[src] & keep[dst] & (src != dst)
            if clust_mask.any():
                su = src[clust_mask]
                sv = dst[clust_mask]
                e_conf = e_attr[clust_mask, 5].clamp(min=0.0)
                d_pred_c = torch.sqrt(((q_pred[su] - q_pred[sv]).pow(2)).sum(dim=-1) + 1e-6)
                d_gt_c = torch.sqrt(((Y_q[su] - Y_q[sv]).pow(2)).sum(dim=-1) + 1e-6).detach()
                l_sch_coh = (e_conf * F.relu(d_pred_c - d_gt_c - 0.03).pow(2)).mean()

        if "aux_prox_emb" in out and "aux_order_score" in out:
            l_sch_aux, _ = compute_sch_aux_loss(out, batch)

    # ------------------------------------------------------------------
    # Total Two-Phase Physics Loss (`M-P0-2` + `M-P0-3`)
    # ------------------------------------------------------------------
    l_phys_sum = 10.0 * l_oob + 2.5 * l_rect_ov + 3.0 * l_dens + 1.5 * l_void
    total = (
        lam_q * l_q
        + 0.80 * l_rel
        + lam_wl * l_wa_hpwl
        + 0.35 * l_pose_c2
        + 0.25 * l_pad_align
        + 0.35 * l_halo
        + 0.40 * l_decoup
        + lam_phys * l_phys_sum
        + 0.25 * l_edge_io
        + 0.30 * l_sch_coh
        + l_sch_aux
    )

    stats = {
        "loss": float(total.item()),
        "L_q": float(l_q.item()),
        "L_rel": float(l_rel.item()),
        "L_WA_HPWL": float(l_wa_hpwl.item()),
        "L_pose_c2": float(l_pose_c2.item()),
        "L_pad_align": float(l_pad_align.item()),
        "L_halo": float(l_halo.item()),
        "L_decoup": float(l_decoup.item()),
        "L_oob": float(l_oob.item()),
        "L_rect_ov": float(l_rect_ov.item()),
        "L_dens_8x8": float(l_dens.item()),
        "L_void": float(l_void.item()),
        "L_edge_IO": float(l_edge_io.item()),
        "L_sch_coh": float(l_sch_coh.item()),
        "L_sch_aux": float(l_sch_aux.item()),
        "util_mean": float(util_b.mean().item()),
        "phase": float(sched["phase"]),
        "lam_q": float(lam_q),
        "lam_wl": float(lam_wl),
        "lam_phys": float(lam_phys),
    }
    return total, stats


__all__ = [
    "MACRO_LAB_ROOT",
    "ensure_macro_lab_on_path",
    "BoardFlowHG",
    "BoardFlowHGv21CompactSchV25",
    "BoardFlowHGv21OnnxWrapper",
    "export_v21_compact_onnx",
    "build_v25_model_from_parent",
    "build_v25_model_scratch",
    "augment_board_v25",
    "collate_macro_batch_v25",
    "compute_sym2pin_mask",
    "compute_c2_symmetry_pose_loss",
    "compute_pad_alignment_features_v25",
    "check_backbone_gradients",
    "get_macro_v25_schedule",
    "compute_macro_loss_v25",
]
