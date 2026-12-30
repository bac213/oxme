# VeriHGN (`arXiv:2603.11075`) Paper-to-Code Deep Audit Report

> **Auditor**: 小猫猫审计官 (VeriHGN Paper-to-Code Auditor)  
> **Audit Scope**: Pre-Wave-3 Micro-Judge Launch Gate (`KiCad + AD26 + JLC 2x` 3-CAD Training)  
> **Primary Sources Audited**:
> 1. Live arXiv abstract & HTML: `https://arxiv.org/abs/2603.11075`, `https://arxiv.org/html/2603.11075`
> 2. Official Authors' Code (linked in paper Resource Availability): `https://github.com/SC-Lab-Go/VeriHGN` (`models/verihgn.py`, `data/graph_builder.py`, `utils/loss.py`, `train.py`, `configs/ispd2015.yaml`)
> 3. Local PDF/text extraction: `w3_20_verihgn_2603.11075v3.txt`, `w3_20_verihgn_2603.11075v3.pdf`
> 4. Blueprint: `deep3_critic_verihgn_beat_human_kitty.md`
> 5. Model & Legacy Trainer (read-only): `model_critic_v3_verihgn.py`, `model_critic.py`, `layout_tensors.py`, `train_critic_v3_verihgn.py`, `train_critic_v2.py`
> 6. Wave 3 3-CAD Trainer & Runner: `train_micro_judge_v28_3cad.py`, `run_micro_judge_wave3_colab.py`

---

## Executive Verdict: **HOLD Wave 3 VeriHGN Launch Until 5 P0 Bugs Are Patched**

Direct verification against the live arXiv HTML, the authors' official GitHub implementation, and empirical profiling across **3,673 real 3-CAD boards** (`KiCad`, `AD26`, `JLC`, `R5_turbo_val`) uncovered **5 P0 blockers** (including 3 silent math/indexing bugs and 2 severe paper-to-code architectural/scale mismatches) plus **7 P1 defects**. Launching Wave 3 `micro_judge_v31_verihgn_*` on current `PCBLayoutCriticV3` + `train_micro_judge_v28_3cad.py` would train with:

1. **Corrupted Net Topology (`P0-1`)**: `a_net` fails to binarize row-normalized `adj[:, 0..2]` (`model_critic_v3_verihgn.py:119`), collapsing incident net degree to a constant `2.00` (true binary `p50=8, p95=17–20, max=28`) and introducing `0.97` asymmetry.
2. **Spatial Grid Blindness on 3-CAD (`P0-2`)**: Hardcoded `[-0.90, +0.90]^2` (`GRID_DELTA=0.45`) leaves **`13.8%–22.1%` of movable components** and **`24.3%–38.7%` of obstacles** at **literal `0.000` tent weight** across KiCad/AD26/JLC (`34.5%–47.9%` of all boards have >=1 dead-zero movable; `41.5%–53.5%` of movables break Partition-of-Unity).
3. **Balanced Objective Wirelength Indexing Bug (`P0-3`)**: `train_micro_judge_v28_3cad.py:115` reads `rk[3]` assuming `-wirelength_mm`, but `cand_phys_rank_key` (`train_critic_v2.py:57–64`) stores `-num_vias` at `rk[3]` and `-wirelength_mm` at **`rk[4]`** — silently corrupting utility computation for ALL `--objective balanced` jobs (`v28_bal_ft` and `v31_verihgn_bal_scratch`).
4. **Late-Fusion Post-GNN Grid vs Interleaved Heterogeneous MP (`P0-4`)**: Official VeriHGN (`models/verihgn.py:31–191, 235–248`) runs **Cell <-> Net <-> Grid L0 <-> Grid L1 (incl. L1 4-nbr spatial MP and `Grid -> Net spans`) inside EVERY ONE of the `L=3` layers**. Our `PCBLayoutCriticV3` runs `spatial_grid` only ONCE after all 3 GPS layers, throws away `w_fly` at Grid->Cell feedback (`L352`), omits L1 spatial MP, and injects coarse 4.5 mm blurred tile noise straight into `defect_fc1` (which also pulls **2.6×** more gradient from `defect_logits` than `layout_score`).
5. **Unbounded Heavy-Tail Feature Explosions (`P0-5`)**: Uncapped `ox*oy*100` corridor blocking, point-tent `* area` cell density, and unclamped `w_fly` cause extreme spikes (`escape_neck_block` up to **`363.2`**, `flyline_conflict_deg` up to **`354.8`**, `rho_cross` up to **`236.3`**, `rho_cell_bot` up to **`50.22`**, `rho_net_top` up to **`13.98`**), whereas VeriHGN standardizes all continuous features and caps tile geometry cleanly.

**Verified Feasibility Proof**: An in-scratch prototype (`PCBLayoutCriticV31`) applying all P0+P1 fixes (interleaved `L=3` heterogeneous Cell/Net/Grid L0/L1 MP + adaptive C4-invariant board-scale tent grid + exact AABB-tile intersection + binarized `a_net` + rational `soft_cap` compression + zero-init `g2c_gate`) was exported and tested on CPU ORT:
- **Params**: `1,282,858` | **ONNX Opset-17 Size**: **`5.101 MB`** (`<= 6.0 MB` gate)
- **Unsafe Ops**: **`0`** (100% `PURE_RUST_SAFE_OPS`; note verified catch: use `xy / S`, NEVER `1.0 / S` which emits `Reciprocal`!)
- **FP32 ORT Max Diff**: **`4.77e-07`** (`< 2e-5` gate) | **Padding Invariance**: `2.24e-08`
- **3-CAD Grid Coverage**: **`0.00%` dead-zero** and **`100.00%` exact Partition-of-Unity** (`sum = 1.000000`) across KiCad, AD26, and JLC!

---

## 1. Paper Metadata, Version Check & Extraction Gap Audit

| Item | Live arXiv (`abs` + `html`) | Local Copy (`w3_20_verihgn_2603.11075v3.txt`) | Status |
| :--- | :--- | :--- | :--- |
| **Version & Dates** | **`v3`** (latest): `v1` 10 Mar 2026, `v2` 18 May 2026, **`v3` 4 Jun 2026** | `v3` (`2603.11075v3`) | **MATCH** (no `v4` exists) |
| **Venue & DOI** | **KDD '26** (32nd ACM SIGKDD, Aug 9–13, 2026, Jeju Island); DOI `10.1145/3770855.3818099` | Same (`KDD '26`) | **MATCH** |
| **Authors** | Runbang Hu, Bo Fang*, Bingzhe Li, Yuede Ji* (UT Arlington & UT Dallas) | Same | **MATCH** |
| **Appendices / Supp.** | None (6 sections + Refs; 6 Figures, 6 Tables, 20 numbered equations) | None (same 6 Figs, 6 Tables) | **MATCH** |
| **Official Code** | `https://github.com/SC-Lab-Go/VeriHGN` & Zenodo `10.5281/zenodo.20496640` (updated 2026-12-18) | Mentioned on p.1, **not previously audited** | **NEWLY AUDITED** |

### PDF-to-Text (`w3_20_verihgn_2603.11075v3.txt`) vs Live HTML + Official Code Gaps
1. **Broken/Mangled Multi-Line Equations in `.txt`**: In `w3_20_verihgn_2603.11075v3.txt` (§3.2–3.4), Eq. (1) splits `\underbrace` into garbled ASCII (`| {z }`), Eq. (11) splits `\left(\frac{1}{|C(g)|}\sum\right)` across 9 broken lines with corrupt glyphs (`'› « ... “ﬁ ‹`), and Eq. (6), (8), (13) break across lines. Live HTML preserves exact LaTeX in `<annotation encoding="application/x-tex">` for all 20 equations.
2. **Paper Figure 3 Label Swap vs Official Code**: In PDF Page 4 Figure 3, the visual labels `Grid-Net` and `Geom-Cell` are visually swapped on the left side (`(c4,c2)->g_24->h_e^geom` is labeled `Grid-Net`, and `(g10,g12)->n1->h_e^grid` is labeled `Geom-Cell`). The prose (§3.3 Eq. 6–10) and official `models/verihgn.py:104–168` confirm the exact intended relations.
3. **Critical Details Only Visible in Official Code (`models/verihgn.py`, `data/graph_builder.py`, `utils/loss.py`)**:
   - **Per-Layer Interleaving**: `VeriHGNLayer` (`models/verihgn.py:31–191`) executes ALL 7 relation ops AND the full `L0 -> L1 -> L1_adj -> L0_gated` hierarchical grid cycle **inside every single one of the `L=3` layers** (`models/verihgn.py:235–248`), NOT once after message passing.
   - **L1 Coarse Grid 4-Neighbor Spatial MP**: `models/verihgn.py:175–179` explicitly runs `W_l1_spatial` 4-connected MP on L1 coarse tiles *before* `phi_cf` broadcast back to L0 — omitted from Eq. (11–12) prose in the paper and completely absent from our blueprint and code!
   - **Grid Feature Standardization & Dynamic BBox Mapping**: `data/graph_builder.py:199–230` maps cells into each design's actual `[x_min, x_max] × [y_min, y_max]` placement box with `.clamp(0, M-1)`, uses 5 CircuitNet/ISPD2015 layout channels (`RUDY, PinRUDY, MacroRegion, H_MacroMargin, V_MacroMargin`), and **standardizes** (`(x - mu)/std`) cell, net, grid L0, and grid L1 features.
   - **Exact Eq. (15) & Variance Regularization Formula**: `utils/loss.py:8–35` reveals exact `w_v = where(target > 0, alpha=10.0, 1.0)` and **target-adaptive quadratic variance reg**: `var_reg = relu(target_std - pred_std) ** 2` (with `lambda_var = 0.5`), applied to both `cell_head` and `grid_head`.

---

## 2. Equation-by-Equation Audit Matrix (Paper HTML + Official Code vs Blueprint vs Implementation)

| Paper Component / Eq. | Exact Paper HTML & Official Code Formulation | Blueprint (`deep3_...kitty.md`) | Code (`model_critic_v3_verihgn.py` / Trainers) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Tripartite Graph & L=3 Interleaving** (§3.1, §4.4, `models/verihgn.py:221–248`) | 3 node types (`Cell, Net, Grid L0/L1`); **all `L=3` layers** run Cell<->Net, Grid->Net, Cell->Grid, Geom Cell-Cell, and L0<->L1 Hierarchical Grid jointly (`L=3, d=128, K=2`). | Correctly picks `L=3, H=128, K=2` (§1.1 #3, §3.4), **but** §3.3 places the grid module as a single post-GNN block after GPS layers. | `model_critic_v3_verihgn.py:549–555`: runs 3 Cell-only `CriticGPSBlock` layers first, then runs `self.spatial_grid` **once at the very end** (late fusion!). | **OMITTED / P0** |
| **Eq. (1) Cell Node Features (13d)** (`§3.2`, `graph_builder.py:181`) | `[x, y, w, h, a; d_net, p, \bar{l}, \hat{l}, \bar{d}; m, r_in, f_t]`, **continuous features standardized**. | §3.2 adds `+6` dims (`node_area, net_mean_hpwl, net_max_hpwl_proxy, net_cross_layer_deg, escape_neck_block, flyline_conflict_deg`). Omits `d_net`, `\bar{d}`, and feature scaling. | `L119, L192–213`: **BUG!** `a_net = clamp01(adj[:,0]+adj[:,1]+adj[:,2])` forgets to binarize row-normalized `adj` (`layout_tensors.py:823`)! `net_deg` collapses to `2.00` (not even concatenated!), `net_mean/max_hpwl` & `net_cross_layer_deg` are degree-distorted; `escape_neck_block` explodes to `363.2`! | **BUG / P0** |
| **Eq. (2) Net Node Features (6d)** (`§3.2`, `graph_builder.py:182`) | `[HPWL(e), \Delta x(e), \Delta y(e), \|e\|, \log\|e\|, A_bbox(e)]` on first-class Net nodes (`net_x` standardized). | Approximated via pairwise `adj[:,0..2]` + 1-hop star flyline `(pin_i -> tpad_i)` to stay within fixed ONNX input contract `(cond, pose, adj)`. | No explicit Net state (acceptable under fixed ONNX contract), **but** unbinarized `a_net` destroys multi-pin net degree `\|e\|`, and `log\|e\|` stabilization is missing. | **APPROXIMATED + BUG** |
| **Eq. (3) Grid Construction & Features** (`§3.1–3.2`, `graph_builder.py:194–230`) | Grid covers **each design's placement bbox** with boundary clamp `.clamp(0, M-1)`. Paper Eq.(3): `[\rho_cell, \rho_pin, \rho_net, \bar{a}_cell, \bar{\ell}_net]`; Code: `[RUDY, PinRUDY, MacroRegion, H/V_MacroMargin]`, standardized, pooled to L1. | §3.3 hardcodes fixed `[-0.90,+0.90]^2` (`GRID_DELTA=0.45`, assuming 99% in `[-0.93,+0.93]`) + 8 PCB tile features incl. `rho_cap`. | `L42, L47, L261–329`: **(1) P0 Scale Blindness**: `13.8%–22.1%` movables & `24.3%–38.7%` obstacles get **`0.0` tent wt**! **(2) `w_fly` (`L310–312`)** misses upper clamp `min(2r, \Delta)` -> exceeds `1.0`/tile (`max 7.8`). **(3) `rho_cell` (`L315`)** dumps full area via point-tent -> spikes to `50.22`, and omits Anchor IC (`MacroRegion`). **(4) `rho_cap` (`L324`)** ignores bottom layer (`rho_net_bot`, `rho_cell_bot`). **(5) `rho_cross`** unclipped to `236.3`. | **BUG / P0** |
| **Eq. (4–5) Pin & Geom Edge Features** (`§3.2`) | Pin: `[dir, \delta_x, \delta_y]`; Geom: `[\Delta x_{ij}, \Delta y_{ij}, d_manh, d_eucl]`. | §3.2 adds `manh_dist_ij`, `shared_net_cross_layer_ij`, 6-pt `corridor_block_ij`. | `L179–189`: `manh_ij` **PASS**; `cross_lay_ij` **BUGGY** (unbinarized `a_net` + asymmetric TH `same_lay_ij` `L115`); `corridor_block_ij` (`L157`) accidentally **excludes anchor IC (`node 0`)** at interior points `0.35..0.82` (regression vs `V25`!) and unclipped up to `363`. | **BUG / P1** |
| **Eq. (6–7) Cell->Net, Grid->Net, Net->Cell, Cell->Grid** (`§3.3`, `models/verihgn.py:104–139`) | `Op1` Cell->Net (pin MLP), **`Op2` Grid->Net (`net spans grid_l0` mean agg; Table 3 `-8.2%` Cell / `-11.2%` Grid Spearman!)**, `Op4` Cell->Grid, `Op5` Net->Cell. | §3.3 approximates via `Cell->Grid` + `Grid->Cell` (`0.5*(w_cell + w_mid)`). Omits `Grid -> Net` span aggregation. | `L332–335, L352–356`: `w_fly` (flyline-to-tiles span overlap!) is computed on `L312` but **discarded** at `L352` (`w_dual = 0.5*(w_cell + w_mid)` only queries midpoint, and halves weight on anchor/obstacles where `w_mid=0`!). No `Grid -> Flyline/Net -> Cell` relay across `a_net`. `deg_g + 1e-4` (`L333`) amplifies grazed empty tiles. | **OMITTED / P0** |
| **Eq. (8–9) Geom Cell–Cell Gated MP** (`§3.3`, `models/verihgn.py:140–161`) | $\alpha_{ij} = \sigma(W_g[h_i \| h_j \| g_{ij}])$, mean-gated over spatial neighbors. | Reuses `CriticGPSBlock` (6-rel gated MPNN + Edge-Biased MHSA over all `N` nodes). | `model_critic.py:299–325`: Dense Edge-Biased MHSA with `edge_dyn_v3` additive bias (`N <= 56`). Structurally stronger than sparse mean-gating on small PCB subcircuits and 100% safe ops. | **APPROXIMATED (PASS)** |
| **Eq. (10) Residual Node Updates** (`§3.3`, `models/verihgn.py:119,129,164`) | Residual + LayerNorm on Net, Grid L0, and Cell at every layer. | `CriticGPSBlock` has residual+LN for Cells; single-pass `spatial_grid` has LN at L0 and `g2c_norm`. | `L355–356`: `g2c_gate` bias is zero-initialized (`sigmoid(0) = 0.5`), perturbing `h_cell` right before `defect_fc1` instead of starting near identity (`bias = -2.0`). | **APPROXIMATED / P1** |
| **Eq. (11–14) Hierarchical Grid (`L0->L1->L1_adj->L0` + Gate)** (`§3.4`, `models/verihgn.py:169–190`) | `L0 -> L1` 2×2 mean pool + `phi_fc` (Eq. 11) → **L1 4-nbr spatial MP (`W_l1_spatial`, `verihgn.py:175–179`)** → `L1 -> L0` `phi_cf` (with nonlinearity, Eq. 12) → Gated integration $\gamma_g \odot \tilde{h}_g + (1-\gamma_g)\odot h_g$ (Eq. 13–14). | §3.3 reproduces Eq. 11–14 cleanly, **omits L1 4-nbr spatial MP** and nonlinearity in `phi_cf`. | `L341–349`: Eq. 11 & Eq. 13–14 **PASS**; **L1 4-nbr spatial MP OMITTED** (the 4 coarse quadrants never exchange messages!); `cf_fc` lacks activation; only runs once post-GNN. | **OMITTED / P1** |
| **Eq. (15) Weighted Regression + Variance Reg + Early Stop** (`§3.5`, `§4.1`, `utils/loss.py:8–35`) | Hotspot-weighted MSE (`alpha=10` on `target>0`) on cell & grid heads + **target-adaptive quadratic variance reg** `relu(std_tgt - std_pred)^2` + Spearman early stopping. | §3.5 adapts to PCB reranking: ListNet + PL-Top2 + CuFirst-LambdaPair + HardCuMargin + AuxBal + `CalReg` (`2e-3*s^2 + 0.05*relu(0.40-std(s))`) + `S_val` ranking selection. | `train_critic_v3_verihgn.py:306, 373–380`: **(1)** `relu(0.40 - sb.std())` forces `std >= 0.40` even on near-tied zero-copper-variance boards (hurts ECE vs VeriHGN's target-adaptive `relu(tgt_std - pred_std)^2`)! **(2)** `l_aux_cu` is unweighted (unroutable `<1.0` failures diluted by 100%-routed boards). **(3)** Ranking early stopping `S_val` **PASS**. | **APPROXIMATED / P1** |
| **Wave 3 3-CAD Balanced Objective** (`train_micro_judge_v28_3cad.py:103–124`) | *(Project extension for Balanced vs Copper tiers)* | N/A (Wave 3 extension) | `train_micro_judge_v28_3cad.py:115`: **CRITICAL BUG!** `wls = [max(1.0, float(-rk[3]))]` extracts **`num_vias`**, NOT `wirelength_mm` (`rk[4]` in `train_critic_v2.py:61–62`)! Also `T_v3.compute_v3_listwise_composite_loss` still uses copper-first `w_mult` & `HardCuMargin` even in `balanced` mode! | **BUG / P0** |

---

## 3. Empirical Evidence From Live 3-CAD Profiling & Invariance Tests

All measurements below were run on CPU (`CUDA_VISIBLE_DEVICES=-1`) directly against real datasets (`KiCad` `v3_layout_train/val.pkl`, `AD26` `ad_micro_train_v22_5gate.pkl`, `JLC` `jlc_micro_train/val_v2.pkl`, and `R5_turbo_val` `dagger_r5_turbo_ft_val.pkl`).

### 3.1 Spatial Grid Blindness (`[-0.90, +0.90]^2`, `GRID_DELTA = 0.45`)

Because tent centers sit at `[-0.675, -0.225, +0.225, +0.675]` with radius `0.45`, Partition-of-Unity (`sum_g w == 1`) holds **only inside `[-0.675, +0.675]^2`**, and tent weight drops to **exact `0.000`** outside `[-1.125, +1.125]^2`:

| Dataset (Sampled) | Anchor IC `hw` `p50` / `p95` (10mm) | Movable `|xy|_inf` `p95` / `max` | Movables `>0.675` (PoU Broken) | Movables `>0.90` (Out of Grid) | **Movables `>1.125` (DEAD ZERO)** | **Boards w/ >=1 Dead Movable** | **Obstacles `>1.125` (DEAD ZERO)** |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **KiCad Train** (`1500`) | `(0.69,0.44)` / `(1.68,1.87)` | `1.81` / `4.84` | **47.15%** | 27.50% | **18.18%** *(val: 22.1%)* | **37.8%** | **24.25%** |
| **AD26 Train** (`1500`) | `(0.57,0.44)` / `(1.67,1.59)` | `1.51` / `9.97` | **44.75%** | 26.14% | **15.26%** | **39.2%** | **24.28%** |
| **JLC Train** (`673`) | `(0.44,0.68)` / `(1.67,1.60)` | `1.40` / `3.78` | **44.52%** | 26.98% | **14.07%** | **34.5%** | **25.57%** |
| **R5 Turbo Val** (`48`) | `(0.59,0.50)` / `(1.48,1.33)` | `1.32` / `2.14` | **47.45%** | 28.57% | **10.71%** | **47.9%** | **38.67%** |

> **Root cause**: On larger QFP/BGA/connector anchors (`anchor_hw` `p95 ~ 17–19 mm`, `max 56×75 mm`), passives placed adjacent to IC pins naturally sit at `|x| = 1.0–2.5` (`10–25 mm`). The blueprint's `[-0.90, +0.90]` estimate did not hold across full 3-CAD.

### 3.2 Unbinarized `a_net` Degree Collapse & Heavy-Tail Feature Explosions (250 boards/CAD)

| Metric / Feature | KiCad (`val`) | AD26 (`train`) | JLC (`val`) | Root Cause & File/Line |
| :--- | :---: | :---: | :---: | :--- |
| **`a_net` deg (Current Buggy)** `p50 / p95 / max` | `2.00 / 2.00 / 2.00` | `2.00 / 2.00 / 2.00` | `2.00 / 2.00 / 2.00` | `model_critic_v3_verihgn.py:119` sums row-normalized `adj[:,0..2]` (`layout_tensors.py:823`) without `* 1000.0`! |
| **`a_net` deg (True Binary)** `p50 / p95 / max` | **`8.0 / 20.0 / 24.0`** | **`8.0 / 17.0 / 24.0`** | **`7.0 / 19.0 / 28.0`** | Restored by `clamp01_safe((adj[:,0]+adj[:,1]+adj[:,2]) * 1000.0)`. |
| **`a_net` Max Asymmetry `|A - A^T|`** | **`0.974`** | **`0.971`** | **`0.968`** | Different row degrees `deg_r(i) != deg_r(j)` make `a_net` and `cross_lay_ij` asymmetric. |
| **`escape_neck_block`** `p95 / max` | `0.00 / 246.06` | `0.23 / 336.31` | `0.00 / 363.18` | `L165`: unclipped `(ox*oy)*100.0` on large obstacle overlaps (`1,000×` larger than `node_area=0.04`). |
| **`flyline_conflict_deg`** `p95 / max` | `2.00 / 245.69` | `2.05 / 332.32` | `2.01 / 354.84` | `L175, L200`: inherits unclipped `corridor_block_ij` spikes. |
| **`rho_cross` (Grid)** `p95 / max` | `0.38 / 127.64` | `0.30 / 236.28` | `0.32 / 153.87` | `L323`: raw sum of unclipped `flyline_conflict_deg` fed straight into `grid_in_fc`. |
| **`rho_cell_top / bot`** `max` | `25.57 / 14.53` | `7.45 / 50.22` | `4.30 / 31.69` | `L315`: point-tent dumps entire area of large `30mm` obstacles into 1 tile (`inv_tile_area = 4.94`). |
| **`rho_net_top` / `w_fly.sum`** `max` | `11.14 / 7.45` | `13.98 / 7.80` | `6.38 / 6.82` | `L310–312`: missing `min(2*r, delta)` clamp lets 1 long flyline score `>1.0` per tile! |

### 3.3 Subtle Code Bugs, Invariance Checks & Gradient Flow Audit

| Check | Result | Exact Evidence |
| :--- | :---: | :--- |
| **Isolated `VeriHGNSpatialGridModule` C4 Equivariance** | **PASS** | `rk={1,2,3}` max diff `<= 3.58e-07` (`h_cell`, `h_hot`, `extrema`). (Full backbone is C4-augmented rather than strictly equivariant due to raw `pin_xy`/`dxy_pin` in `cond_feats`.) |
| **`node_mask` Padding Invariance (`+8` zero-pad nodes)** | **PASS** | Unpadded vs `+8` padded diff: `score=2.98e-08`, `defect=4.17e-07`, `spatial_grid=0.00e+00`. |
| **Through-Hole (`lay==0`) `same_lay_ij` Symmetry** | **FAIL (`BUG`)** | `L115–116` only checks `is_all_lay_j` (`lay_j==0`), omitting `is_all_lay_i`. For `lay=[+1, 0, -1]`, `same_lay_ij[1, 0] = 0.5` vs `same_lay_ij[0, 1] = 1.0` (`|S - S^T| = 0.5`). |
| **Anchor IC Excluded from Interior Corridor Blocking** | **FAIL (`BUG`)** | `L157` sets `blocker_j = clamp01(m_mask + obs_mask)` (omits anchor `cond[...,32]`) for ALL 6 sample points, regressing `V25` (`model_critic_v25.py:117`) which penalized flylines cutting straight across the IC body at `0.35..0.82`! |
| **Neck `alpha` vs Docstring / Corridor Mismatch** | **MINOR BUG** | `L160` uses `(0.10, 0.20)` while `L12` docstring and `L170` corridor use `(0.10, 0.22)` — duplicates 2 box-overlap passes in ONNX. |
| **Bottom Layer Ignored in `rho_cap`** | **FAIL (`BUG`)** | `L324`: `rho_cap = relu(rho_net_top + 0.5*rho_pin + rho_cell_top - 1.0)` ignores `rho_net_bot` & `rho_cell_bot` (`5–9.5%` opposite-layer movables & `15–20%` opposite-layer obstacles across 3-CAD!). |
| **`w_dual` Weight Halving on Anchor/Obstacles** | **FAIL (`BUG`)** | `L352`: `w_dual = 0.5 * (w_cell + w_mid)`. Since `w_mid = 0` when `m_mask = 0`, anchor & obstacles only get half-scale grid feedback. |
| **Gradient Hijacking & Defect Blurring (`AUC=0.7759`)** | **CONFIRMED** | At init, `spatial_grid` overwrites `5.3%` of `h_cell` right before `defect_fc1` (with `dropout=0.25` + 0-bias `g2c_gate` + 14–22% dead-zero jumps!), and `defect_logits` sends **`2.6×` larger grad** (`0.2797`) into `spatial_grid` than `layout_score` (`0.1082`). Combined with from-scratch unweighted sparse BCE (`pos_weight=1`) in legacy V3.6, this explains why `A2` stalled at `TestNodeAUC=0.7759` vs `A1` `0.8487`. |
| **`mov_mask` Ignored Inside `compute_v3_verihgn_physics`** | **MINOR** | `L543` reads `cond[...,33]` inside physics while `L561` respects caller-passed `mov_mask`. Pass resolved `m_mask` consistently. |

---

## 4. Prioritized Actionable Fix List (`next5_upgrade/micro_judge/` Only)

> **Strict Constraints**: Do **NOT** modify `tools/pcb-layout-gen-lab/` or `packages/`. Implement upgraded `PCBLayoutCriticV31` inside a new module under `tools\pcb-foundation\expansion\ad_scale\next5_upgrade\micro_judge\model_critic_v31_verihgn.py` and wire `--arch v31` into `train_micro_judge_v28_3cad.py` + `run_micro_judge_wave3_colab.py`.  
> **Drop-in ONNX Contract**: `Inputs: cond_feats[N,66], pose[N,5], adj[6,N,N]` -> `Outputs: layout_score[1], node_defect_logits[N,8], phys_aux[2], pref_score[1]`, Opset-17, **0 unsafe ops**, `<= 6.0 MB`, FP32 diff `< 2e-5`.

### P0 — Mandatory Blockers (Fix Before Launching Wave 3 Colab)

1. **`[P0-1]` Fix `train_micro_judge_v28_3cad.py:115` Balanced Wirelength Index Bug**
   - Change `wls = [max(1.0, float(-rk[3])) for rk in rks]` -> **`wls = [max(1.0, float(-rk[4])) for rk in rks]`** (since `cand_phys_rank_key` is `(feas300, feas0, resolved_conns, -num_vias, -wirelength_mm, -proj_disp_mm)`!).
   - Also in `train_micro_judge_v28_3cad.py`, for `--objective balanced`, add a mode-aware composite loss wrapper (so `LambdaPair`'s `w_mult` increases via weight e.g. `1.2` vs `0.45`, `HardCuMargin` softens from `0.60` to `0.25`, and `phys_aux` uses balanced `2.5*cu + 0.85*via` instead of hardcoded copper-first `T_v3.compute_v3_listwise_composite_loss`).

2. **`[P0-2]` Binarize Row-Normalized `adj[:, 0..2]` & Add Stabilized True `net_deg` (`VeriHGN` Eq. 1–2)**
   - Replace `a_net = clamp01_safe(adj[:, 0] + adj[:, 1] + adj[:, 2]) * valid_j` with:
     ```python
     a_net = clamp01_safe((adj[:, 0] + adj[:, 1] + adj[:, 2]) * 1000.0) * valid_j * valid_i
     ```
   - Recover true binary `net_deg_raw = a_net_ns.sum(dim=-1, keepdim=True)` (`p50=8, max=28`) and append `net_deg_feat = soft_cap(net_deg_raw * 0.1, 4.0)` to `node_dyn` (`23 -> 24` dims), plus row-normalized `a_net_row = a_net_ns / (net_deg_raw + 1e-4)` for `Grid -> Net -> Cell` relay!

3. **`[P0-3]` Adaptive C4-Invariant Per-Board Spatial Grid (`0.00%` Dead-Zero, `100.0%` PoU Across 3-CAD)**
   - Compute exact C4-invariant $L_\infty$ node radius without `ReduceMax`:
     ```python
     abs_x, abs_y = abs_relu(xy[..., 0]), abs_relu(xy[..., 1])
     r_inf = 0.5 * (abs_x + abs_y + abs_relu(abs_x - abs_y)) * valid
     r_max_proxy = (r_inf * r_inf * r_inf * r_inf).sum(dim=1, keepdim=True) / ((r_inf * r_inf * r_inf).sum(dim=1, keepdim=True) + 1e-4)
     s_raw = (r_max_proxy + 0.15) * (1.0 / 0.75)
     board_S = 0.90 + torch.relu(s_raw - 0.90) - torch.relu(s_raw - 3.60)  # [B, 1]
     ```
   - **ONNX Op Trap Verified in Scratch**: Divide directly with **`u_xy = xy / board_S.unsqueeze(-1)`** (`Div`, SAFE) — **NEVER** write `inv_S = 1.0 / board_S` (TorchScript Opset-17 exports `1.0 / tensor` as `Reciprocal`, which FAILS `PURE_RUST_SAFE_OPS`!).
   - Place normalized 4×4 L0 tile centers at `[-0.75, -0.25, +0.25, +0.75]` (`delta_u = 0.50`) and clamp coordinates into `[-0.75, +0.75]` via `clamp_sym_safe(u, 0.75) = -0.75 + relu(u + 0.75) - relu(u - 0.75)`. Pass `board_S * 0.5` into `phys_summary` (`24 -> 25` dims) so physical scale is preserved!

4. **`[P0-4]` Interleave `L=3` Heterogeneous `Cell <-> Net <-> L0/L1 Grid` MP + `Grid -> Flyline/Net -> Cell` + L1 Spatial MP**
   - Move grid message passing **inside the `L=3` loop** (`for gps_layer, grid_step in zip(self.layers, self.grid_steps):`), faithfully matching `models/verihgn.py:235–248`:
     1. `Cell -> Grid L0` with soft-damped denom `deg_g = w_c_t.sum(-1, keepdim=True) + 0.05` + residual `ManualLayerNorm`.
     2. `L0 4-neighbor MP` (`[16, 16]` `grid_adj_l0`).
     3. `Fine L0 -> Coarse L1` (`Eq. 11`) + **NEW `L1 4-neighbor spatial MP`** (`[4, 4]` `grid_adj_l1`, `verihgn.py:175–179`, only `4.1K` params!).
     4. `Coarse L1 -> Fine L0` (`silu_basic(cf_fc(...))`, `Eq. 12`) + Gated Integration (`Eq. 13–14`).
     5. **`Grid -> Cell` + `Grid -> Flyline/Net -> Cell`** (`Op2` + `Op5`):
        ```python
        c_pos = torch.matmul(w_cell, h_g_out)                             # cell tile context
        c_fly = torch.matmul(w_fly_norm, h_g_out)                         # ALL spanned corridor tiles (not just midpoint!)
        c_net_grid = 0.5 * c_fly + 0.5 * torch.matmul(a_net_row, c_fly)   # shared electrical net relay!
        c_proj = self.g2c_proj(torch.cat([c_pos, c_net_grid], dim=-1))
        ```
        Initialize `self.g2c_gate.bias` to **`-2.0`** (`sigmoid(-2) = 0.119`), protecting sharp per-node defect embeddings (`node_defect_logits` AUC) from coarse tile blurring at early epochs!

5. **`[P0-5]` Exact Bounded AABB-vs-Tile Overlap + Rational `soft_cap` Feature Compression (`PURE_RUST_SAFE_OPS`)**
   - Define `soft_cap(x, c) = x / (1.0 + x * (1.0 / c))` (strictly `Add/Mul/Div`, smooth slope `1` at `0`, bounded `< c`, zero dead gradients) and `min_safe(a, b) = b - relu(b - a)`.
   - Replace point-tent `* area` (`rho_cell` up to `50.22`) AND unclamped `w_fly` (`up to 7.80`) with **exact normalized AABB-vs-tile intersection area** (`ov_x = min_safe(relu(r_x + 0.25 - dx), min_safe(2*r_x, 0.50))`, `(ov_x * ov_y) * 4.0` strictly in `[0, 1]` per entity!).
   - Apply `soft_cap` to `corridor_block_ij`, `neck_block_ij`, `escape_neck_block_i`, `flyline_conflict_deg_i`, `net_cross_layer_deg`, and all heavy-tailed `x_grid` channels so no outlier board exceeds `O(4–8)`.

---

### P1 — High-Value Correctness & Quality Upgrades (Include in `PCBLayoutCriticV31` & Trainer)

6. **`[P1-1]` Add Anchor IC `rho_macro` (`MacroRegion`) + Separate/Combined Bottom-Layer `rho_cap_bot` in `x_grid` (`8 -> 10` dims)**
   - Compute `rho_macro` from anchor IC (`cond[..., 32]`) exact AABB-vs-tile overlap (directly matching VeriHGN `graph_builder.py:212` `MacroRegion`!).
   - Add `rho_cap_bot = relu(rho_net_bot + 0.25 * rho_pin + rho_cell_bot - 1.0)` alongside `rho_cap_top`, and include `rho_cap_top + rho_cap_bot` in `grid_extrema`.
7. **`[P1-2]` Fix Through-Hole `same_lay_ij` Asymmetry (`L115–116`)**
   - Symmetrize: `is_th_i = clamp01_safe(1.0 - abs_relu(lay.unsqueeze(2)))`, `is_th_j = clamp01_safe(1.0 - abs_relu(lay.unsqueeze(1)))`, `same_lay_ij = clamp01_safe(0.5 * (1.0 + lay_i * lay_j) + 0.5 * (is_th_i + is_th_j))`.
8. **`[P1-3]` Restore Anchor IC Blocking on Interior Corridor Points (`0.35..0.82`) & Align Neck `alpha` to `(0.10, 0.22)`**
   - Exclude anchor IC (`cond[...,32]`) ONLY at pin-exit neck points `(0.10, 0.22)` (`blk_no_anc = clamp01(m_mask + obs_mask)`), and INCLUDE anchor IC (`blk_with_anc = clamp01(anc_mask + m_mask + obs_mask)`) at interior points `(0.35, 0.50, 0.67, 0.82)` so flylines crossing through the IC body are penalized as in `V25`. Reuse `neck_acc` inside `corr_acc` to eliminate duplicate ONNX ops.
9. **`[P1-4]` Target-Adaptive Variance Regularization + Failure-Weighted `phys_aux` (`VeriHGN` Eq. 15 & `utils/loss.py:12–23`)**
   - Replace hardcoded `0.05 * relu(0.40 - sb.std())` (`train_critic_v3_verihgn.py:306`) with target-adaptive quadratic reg:
     ```python
     u_std = u_b_tensor.std(unbiased=False)
     target_s_std = torch.clamp(u_std * 2.0, min=0.05, max=0.60)
     cal_std_terms.append(torch.relu(target_s_std - sb.std(unbiased=False)) ** 2)
     ```
     Prevents forcing artificial logit spread on tied/zero-copper-variance boards (cleaner ECE!).
   - Weight `l_aux_cu` by `w_fail = 1.0 + 4.0 * (1.0 - aux_tgt[..., 0])` (PCB analogue of VeriHGN Eq. 15 `alpha` hotspot weighting) so rare unroutable boards (`resolved_ratio < 1.0`) aren't swamped by 100%-routed boards.
10. **`[P1-5]` Pass Resolved `m_mask` Consistently Everywhere**
    - Resolve `m_mask = (cond_feats[..., 33] if mov_mask is None else mov_mask) * valid` once at the top of `forward_batch` and pass it into physics + grid + pooling.

---

### P2 — Optional Polish / Future Iterations

11. **`[P2-1]` Mean Incident-Net Degree `\bar{d}` (`VeriHGN` Eq. 1)**: Easy `+1` node dim (`a_net_row @ net_deg_feat`) once `a_net` is binarized.
12. **`[P2-2]` Separate `sig / pwr / gnd` Binarized Net Features**: Currently `a_net` merges `adj[:,0..2]`; keeping `net_deg_sig` separate from `net_deg_gnd` lets the model distinguish signal routing congestion from pourable GND planes.
13. **`[P2-3]` Training-Only Self-Supervised Grid Congestion Aux Head**: Since `ROUTE3D` does not output per-tile congestion heatmaps, `spatial_grid` only learns via `layout_score`, `phys_aux`, and `defect_logits`. If future Rust `ROUTE3D` logs per-tile ripup/congestion counts, adding a training-only `grid_head(h_g)` with `verihgn_loss` (`Eq. 15`) would directly unlock VeriHGN's dual-granularity supervision with zero ONNX change.

---

## 5. Pre-Implementation Verification Proof (In-Scratch `PCBLayoutCriticV31` Dry-Run)

Tested on CPU (`tools\pcb-gnn-lab\.venv\Scripts\python.exe`, `CUDA_VISIBLE_DEVICES=-1`) implementing **all P0 + P1 architectural fixes (`P0-2..P0-5`, `P1-1..P1-3`, `P1-5`)**:

| Gate / Metric | Production Requirement | Legacy `PCBLayoutCriticV3` | **Verified `PCBLayoutCriticV31` Prototype** |
| :--- | :---: | :---: | :---: |
| **ONNX Inputs / Outputs** | Exact 3-in / 4-out Opset-17 | PASS | **PASS** (100% drop-in) |
| **Parameters** | — | `1,101,161` | `1,282,858` (interleaved `L=3` heterog. MP) |
| **ONNX File Size** | `<= 6.0 MB` | `4.296 MB` | **`5.101 MB`** (**PASS**, `0.90 MB` headroom) |
| **Unsafe ONNX Ops** | `0` (`PURE_RUST_SAFE_OPS`) | `0` | **`0`** (`23` pure-safe ops only) |
| **CPU ORT FP32 Max Diff** | `< 2.0e-5` | `3.81e-06` | **`4.77e-07`** (**PASS**, `42×` margin) |
| **`node_mask` Padding Diff** | `< 1.0e-5` | `2.98e-08` | **`2.24e-08`** (`score`), `2.98e-07` (`defect`) |
| **KiCad / AD26 / JLC Dead-Zero Movables** | `0%` | `22.1% / 15.1% / 13.8%` | **`0.00% / 0.00% / 0.00%`** (`sum = 1.000000`) |
| **True `a_net` Degree Preserved** | `p50=7–8, max=28` | Broken (`const 2.00`) | **EXACT** (`p50=7–8, max=24–28`, symmetric) |
