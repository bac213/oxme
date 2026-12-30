# OXME V4 Pre-Launch Academic HTML Algorithm & Code Audit

- **Date**: `2026-12-26`
- **Scope**: Complete formula-by-formula audit of all **17 original arXiv HTML papers** (`2,951` extracted `<math alttext="...">` exact LaTeX formulas archived in `research/papers/v4_html/`) against every V4-bound training/architecture file in `src/pipelines/next6/`, `src/pipelines/micro/`, `src/core/draft/`, `src/core/sense/`, and `V4_SCHEMATIC_TRAIN_SERVE_SPEC.md`.
- **Audit Method**: 3 independent parallel research subagents auditing (1) **Flow-RL / Micro**, (2) **Reward-Critic / Ranking / Debiasing**, and (3) **Optimizer / Multi-Task / Draft-Sense GNN** directly against exact arXiv HTML MathML + Next6 `metrics.json` empirical trajectories.

---

## 0. Executive Verdict: 17 `P0-Bug`s Caught Before Tonight's V4 Training Wave

Every single anomaly observed in Next6 evaluations has been traced to exact mathematical/code root causes and now has an explicit V4 patch:

| Next6 Anomaly / V4 Risk | Root Cause Proven by HTML Paper Audit | Primary P0/P1 Fix IDs |
| :--- | :--- | :---: |
| **`Draft-Judge v3.4` CAD Probe AUC jumped `0.523 -> 0.830`** | Raw input leak (fixed in `v4_sch_features.py`) **+** `w_hsic * l_hsic ≈ 0.0009` (`<0.1%` of loss, `20×–667×` below `2510.23751`) **+** biased V-stat HSIC cone-collapse floor **+** `BandRank` CAD-confounded Codex grades (200× stronger) **+** `NorMuon` on `score_fc1` orthogonalizing away tiny HSIC **+** selection metric blind to `probe_auc`. | `R3, R6, R7` |
| **`WARM` lost `0/6` across all Next6 Critic runs** | `bak_eps=[22,27,32]` never reached on `ep=16` early stop (`bak_snaps={}`) **+** averaging mixed `raw`/`ema` early-stopped `best_ep` instead of final EMA endpoints (Remark 2) **+** varying `lambda_anchor` across branches (conflicting logit scales!) **+** starting from overfit late RM checkpoints instead of shared pre-RM base. | `R5, R9` |
| **`Micro v4.1 NFT` slashed WL `-4.59mm` & raised K1 `+0.32pp`, yet trailed `guard` `-0.13pp` on Turbo T2 Cu (`zvCu 38%->57%`)** | Per-row separate DMD denominator breaks Theorem 3.2/A.4 on low-D PCB graphs (`-15%` Cu-tail undershoot, `+13%` tight-WL overshoot, `99.7%` loss of `r=0.5` spring) **+** low-temp same-layer vs high-temp dual-layer pooled baseline repels exploration **+** `k∈{7,8,9}` 30%-step `pm==0` 8-class CE bug. | `M1, M2, M3` |
| **`Draft v3.4 FT-FAMO` degraded monotonically from Epoch 1** | Pre-step FAMO ran `edge_drop=0.06/0.12` + Dropout while post-step ran `edge_drop=0.0` + fresh Dropout → `100×` fake positive `delta` crushed `blk`/`flow` `2.7×–3.1×`; plus `1/d_i` log-loss jolted converged FT heads on step 1. | `O2, O3, O10` |
| **`Sense v2.6 Scratch` `+4.89pp` `ext45` OOD vs `-1.57/-2.69pp` `ad/jlc`** | `100%` of `ad/jlc` drop was ONE rare class (`diff_pair_leg` `-20.7/-15.2 pp`): FAMO starved `role` (`0.73->0.28`), plus triple suppression (TAM + Focal + `hn_w=0.08` + Stage-2 TAM); also caught `TAM` `3–5×` diagonal self-loop inflation and `OptComp` shortcut leak! | `O4, O5, O9, O11` |
| **V4 `Draft v3.5` Track A `44→52` Expansion Landmine** | `SchLayoutGPS` concatenates `x_in = [node_feats, pin_side_feats]`, so expanding `44→52` shifts `pin_side_feats` (`44:56→52:64`) AND expands **all 6 matrices** (`input_proj` + all 5 head `*_fc1.weight`) AND changes `slot_fc2[6:8]` target scale (`8→12` grids); plus `NorMuon` mathematically breaks pretrained / zero-init FT matrices! | `O1, O7` |
| **`Micro-Judge` `r6_tr = 0` & Padded ListMLE Contamination** | `V28._prepare_r5_groups` hardcoded `dagger_r5_*` glob (`r6_tr=0` across all 4 Next6 runs!) **+** `tie_aware_listmle_loss` lacked `cand_mask` so zero-padded dummy slots entered `logsumexp` as strictly worse competitors! | `R1, R2` |

---

## 1. Track A — Flow-RL & Micro (`Micro v4.2`) Audit

**Papers Audited**: `DiffusionNFT (2509.16117)`, `GRPO-Guard (2510.22319)`, `DAPO (2503.14476)`, `Dr.GRPO (2503.20783)`.  
**Code Audited**: `src/pipelines/next6/micro/train_micro_v41_nft_guard.py`, `src/pipelines/micro/{train_micro_v40_mix_dflow.py, micro_v40_utils.py}`, `src/core/micro/src/flow_v3_math.py`.

### Verified-Exact Primitives (Keep As-Is)
- `DiffusionNFT` implicit policies $v_\theta^+ = (1-\beta)v^{\text{old}} + \beta v_\theta$, $v_\theta^- = (1+\beta)v^{\text{old}} - \beta v_\theta$ (Eq. 5), reversed-time clean predictor $\hat{x}_1 = x_t + (1-t)v_\theta$, optimality mapping $r = \frac{1}{2} + \frac{1}{2}\operatorname{clip}((R - \bar{R})/Z, -1, 1)$, and post-mix illegal-bottom masking.
- `GRPO-Guard` Fokker-Planck SDE kernel (`flow_v3_math.py:29-34`), Gaussian RatioNorm `log_r_x` (`L615-617`), and step-invariant reweighting `delta_k = s_bar / (h * (1 + k_coeff * t_k))` (`L620`, actually correcting the typo in paper Sec. 3.2.3!).
- `Dr.GRPO` LOO advantage without per-group `/ std(R)` and board-constant $1/\sqrt{2N_i}$ normalization in `grpo_guard`.

### Mandatory V4 Patch Table (`Micro v4.2`)

| ID | Severity | File & Lines | Exact Bug / Drift vs HTML Paper | Required V4 Fix |
| :---: | :---: | :--- | :--- | :--- |
| **`M1`** | **`P0-Bug`** | `train_micro_v41_nft_guard.py:474-483` | Per-row branch-separate `norm_pos`/`norm_neg` breaks `2509.16117` Thm. 3.2/A.4 on low-D graphs ($2N_{\text{mov}} \approx 6\text{--}24$): `-15%` `+1 Cu` tail undershoot, `+13%` tight-WL overshoot, `99.7%` loss of `r=0.5` spring. | Single batch-level stop-grad scalar from `v_old`: `err_old = (x_t + (1-t_k)*v_old - xy_1)*mm_e`; `norm_t = (err_old.abs().sum()/denom_n.sum().clamp_min(1.0)).detach().clamp_min(1e-3)`. |
| **`M2`** | **`P0-Bug`** | `train_micro_v41_nft_guard.py:179,189-195,450-451,853` | Rollout uses shrunken `temps=[0.35..0.96]` (`0.48×` prior var vs `1.0×` at `L450`) AND couples low temps to `forbid_bottom=True` vs high temps to `forbid_bottom=False`, then pools 1 group mean (violates Lemma A.2 & Dr.GRPO App. A). | Sample NFT rollout `xy_init` at `temp=1.0` matching `L450`; decouple `forbid_bottom` from temperature and compute **subgroup-wise** means (or uniform `forbid_bottom` per board-group `75%/25%`). |
| **`M3`** | **`P0-Bug`** | `train_micro_v41_nft_guard.py:219-227,454,493-502` | Rollout unmasks `pm==0` at `k=0..6`, while `L454` keeps `pm==0` masked everywhere. At `k∈{7,8,9}` (`30%` of steps), `hid_mov` has **100% `pm==0` nodes** trained with full 8-class CE on arbitrary 180° token `z_1` (breaking SFT layer-only invariance). | Gate `loss_z` to `k < unmask_steps`; split `loss_z` identically to SFT (8-class CE on `pm>0.5` normalized by fixed `free_z_g`, plus `logsumexp(0:4)`/`(4:8)` layer-only CE on `pm<0.5` normalized by fixed `free_fb_g`); unmask `pm==0` consistently in `z_s` at rate `s_k`. |
| **`M4`** | **`P0-Bug`** | `train_micro_v41_nft_guard.py:894-906` | `grpo_guard` never runs DAPO Dynamic Sampling (`2503.14476` Eq. 11) → `zvCu = 56.5%` avg (`65%` late, `100%` peak). | Add DAPO dynamic oversampling (up to `2.5×` cap, excluding `all_sampled_idxs` across rounds) + mask out remaining `prio=0` groups. |
| **`M5`** | **`P0-Bug`** | `train_micro_v41_nft_guard.py:565-568,617,623,636` | `clip_z = 0.0%` on **120/120 steps** (`eps_z=[0.10, 0.16]` ~8× too loose); continuous RatioNorm uses `1.67×` asymmetric `eps_x=[0.03, 0.05]` contradicting GRPO-Guard Sec. 4.1 & Fig. 12. | Continuous RatioNorm: **symmetric** `eps_low_x = eps_high_x = 0.012..0.015` (target `3–8%` balanced tails). Discrete CTMC Clip-Higher: **`eps_low_z=0.015, eps_high_z=0.025`** (target `2–10%`). |
| **`M6`** | `P1-Drift` | `L444-534` | Single scalar `k_val` per step + immediate `opt.step()` causes `10×` `(1-t_k)` swing vs constant `w_vel_ref`. | Accumulate `t_samples=4` distinct `k` values (`total_loss / 4`) before 1 `opt.step()` per epoch. |
| **`M7`** | `P1-Drift` | `L100-105,321` | `alpha_wl=0.55` at `0.75*ref_l` + `1/n` reward division (`6.25×` weaker copper on 25-conn boards) + unmasked `prio=0/1` fallback. | Set `alpha_wl=0.25–0.30`, WL deadzone `0.90*ref_l`, normalize by `sqrt(n)` or `min(n, 12)`, mask `prio=0`, downweight `prio=1` to `0.25×`. |
| **`M8`** | `P1-Drift` | `L868,964,216 vs 773` | Aggressive EMA ramp (`0.008*step → 0.85`) causes 40-update lag; `damped_alpha=0.0` train vs `0.15` eval mismatch. | Gentler EMA `min(0.55, max(0.05, 0.004*step))`, eval both `model` & `model_old`, and align `damped_alpha`. |
| **`M9`** | `P2-Tuning` | `L917-937,495` | `window_l=4` gives dead pose step `k=7`; `st_last` logs only microbatch 4. | Cap `window_l <= 3`; average epoch-2 stats and log `clip_low/high` separately for `x` and `z`. |

---

## 2. Track B — Reward-Critic, Ranking & Debiasing (`Draft-Judge v4` & `Micro-Judge v4`) Audit

**Papers Audited**: `CARD-HSIC / Debias RM (2510.23751)`, `BandRank (2612.36574)`, `InfoRM (2402.09345)`, `WARM (2401.12187)`, `Adaptive Margin / PoP (2509.22851)`, `BTT (2410.05328)`, `MMPO (2410.03145)`, `VeriHGN (2603.11075)`.  
**Code Audited**: `src/pipelines/next6/common/losses_ranking.py`, `src/pipelines/next6/draft_judge/train_draft_judge_v34_next6.py`, `src/pipelines/next6/micro_judge/{model_critic_v32_verihgn.py, train_micro_judge_v32_next6.py}`.

### Verified-Exact Primitives (Keep As-Is)
- `BandRank` softplus anchor loss (`losses_ranking.py:22-61`, exact logit bounds `(-0.4055, +0.4055, +1.3863)`), pure `MMPO` soft-target BCE (`L124-135`, keep `margin_scale=0.0`), inline Draft-Judge `BTT` tie NLL (`train_draft_judge_v34_next6.py:165-172`).
- `Micro-Judge` `InfoRM` unactivated VIB head + deterministic `.eval()`/ONNX export (`model_critic_v32_verihgn.py:389-396`), `VeriHGN` L0↔L1 gated hierarchy (`model_critic_v31_verihgn.py:57-153`), and 100% `ManualLayerNorm` (zero BatchNorm) design.

### Mandatory V4 Patch Table (`Draft-Judge v4` & `Micro-Judge v4`)

| ID | Severity | File & Lines | Exact Bug / Drift vs HTML Paper | Required V4 Fix |
| :---: | :---: | :--- | :--- | :--- |
| **`R1`** | **`P0-Bug`** | `train_micro_judge_v32_next6.py:664,686` (`v28:444`) | `V28._prepare_r5_groups(d6_dir, ...)` hardcodes `glob("dagger_r5_*_{split}.pkl")` → **`r6_train_groups = 0`** across all 4 Next6 runs & bypassed R6 leak guard! | Add `prefix` arg (`glob(f"{prefix}_*_{split}.pkl")`) for `dagger_r6` and `assert len(r6_tr_groups) > 0` whenever `--dagger6-dir` is passed. |
| **`R2`** | **`P0-Bug`** | `losses_ranking.py:64-111` + `train_micro_judge_v32_next6.py:117-118` | `tie_aware_listmle_loss` has no `cand_mask`: `u_masked=-1e9` satisfies `u_j < u_i - 0.03`, injecting unmasked zero-padded dummy logits into `logsumexp` denominators! | Add `mask: Optional[torch.Tensor]`, pass `mask=cm`, exclude `~mask_ord` from both outer `i` and inner `strictly_worse` sets! |
| **`R3`** | **`P0-Bug`** | `losses_ranking.py:166-167` | `torch.cdist(x, x, p=2).pow(2)` takes `sqrt(0)` on diagonal/duplicate rows → unstable/NaN autograd! | Replace with smooth `(x.unsqueeze(1) - x.unsqueeze(0)).pow(2).sum(-1)` and upgrade to **Song et al. unbiased U-statistic HSIC / unbiased CKA** (zeroed diagonals, no cone-collapse bias!). |
| **`R4`** | **`P0-Bug`** | `train_draft_judge_v34_next6.py:109` vs `losses_ranking.py:184` | Forward clamps `logvar` to `[-8, 2]` while KL loss clamps to `[-6, 2]` → `[-8, -6)` zero-KL-grad escape hatch! | Unify both clamps strictly to `[-6.0, 2.0]`. |
| **`R5`** | **`P0-Bug`** | `train_draft_judge_v34_next6.py:473,491-493` | `bak_eps=[22, 27, 32]` never fired on `ep=16` early stop → `bak_snaps={}` → all 3 WARM branches initialized from identical `ep=5` ckpt. | Capture Baklava checkpoints dynamically before `early_stop_min_ep` (e.g., mid-Stage-1 pre-convergence base), never allowing empty `bak_snaps`. |
| **`R6`** | **`P0-Bug`** | `train_draft_judge_v34_next6.py:82-89` | Hardcoded raw Codex BandRank cutoffs `(3.20, 3.70, 4.15)` will imprint AGY/Codex/Gemini engine bias in V4. | Map BandRank tiers strictly from **SD-equated continuous z-scores** (e.g., `(-0.75, 0.0, +0.75)` or per-engine quantiles, defects → `0`). |
| **`R7`** | `P1-Drift` | `train_draft_judge_v34_next6.py:189,224-247`, `optimizers.py:56`, `train_micro_judge_v32_next6.py:210-215` | `w_hsic=0.15` gave `w_hsic*l_hsic ≈ 0.0009` (`<0.1%` of loss, `20×–667×` too weak vs `2510.23751`), biased HSIC + fixed `σ=1.0`, `NorMuon` on `score_fc1` stalled HSIC, and selection metric ignored `probe_auc`. | (1) Unbiased CKA/HSIC on **deduplicated** unique boards/graphs using exact delta kernel $YY^\top$ for `cad_oh` **+ `engine_oh`** and median RBF for `log_n`; (2) Raise effective weight (`w_nhsic = 0.15–0.30` or raw unbiased `3.0–10.0`); (3) Keep `score_fc1` on **AdamW**; (4) Add `probe_auc <= 0.60` gate/penalty in model selection + audit `engine_probe_auc`! |
| **`R8`** | `P1-Drift` | `train_draft_judge_v34_next6.py:92-112` | Draft-Judge applies InfoRM VIB to post-SiLU `h_pool` (asymmetric `>=-0.278`, fights `score_norm` & HSIC). | Place VIB on unactivated pre-SiLU mean with `aux_logvar` reading pre-head `comb` (or disable VIB on frozen-head Draft-Judge and keep clean VIB on Micro-Judge). |
| **`R9`** | `P1-Drift` | `train_draft_judge_v34_next6.py:489-515`, `train_micro_judge_v32_next6.py:774-820` | WARM started from overfit late RM epochs, averaged mixed `raw`/`ema` `best_ep`, varied `lambda_anchor` across branches, and reset `aux_logvar`. | Follow `2401.12187` strictly: shared pre-convergence init, **identical loss (`lambda_anchor`) & optimizer** across branches, carry `aux_logvar`, vary only seed/data-order/mild LR & dropout, average **final EMA endpoints**! |
| **`R10`** | `P1-Drift` | `losses_ranking.py:114-121,143-153`, `train_draft_judge_v34_next6.py:175-185` | `btt_tie_loss` clamps `dr` to `[-12,12]` (zero grad outside); PoP adds undocumented `extra_gap` (`0.15/0.30`), truncates `[:min(n_s, n_w)]`, and compares cross-engine in Draft-Judge. | Use exact unclamped `softplus(log_th - dr) + softplus(log_th + dr) - log(th^2 - 1)`; set `extra_gap=0.0`; use random/Cartesian PoP pairing; restrict V4 Draft-Judge PoP strictly to **within-engine** pairs on SD-equated $\Delta z$! |
| **`R11`** | `P1-Drift` | `model_critic_v32_verihgn.py:400-405` | `grid_aux_head` regresses deterministic input channels (`rho_cap + 0.5*rho_cross`) rather than real routed congestion (`2603.11075` Eq. 15). | Supervise `grid_aux_head` on real per-tile routed congestion/overflow whenever available in V4 DAgger packs (proxy fallback otherwise). |
| **`R12`** | `P2-Tuning` | `train_draft_judge_v34_next6.py:125-128`, `losses_ranking.py:183`, `model_critic_v31_verihgn.py:141` | `mmpo_gamma=1.6` needs rescaling for SD-equated $\Delta z$ (`0.8–1.0`, tie `|\Delta z|<=0.35`); `w_score_l2=1e-4` allowed `score_l2=15.9`; optional `ManualLayerNorm` on L1 grid. | Rescale `mmpo_gamma` & tie cutoff to $\sigma$-units; restore `w_score_l2=5e-4` (or soften `l_def_bt` `q=0.98`); tune `beta_ib` for `per_dim`; optionally add L1 `ManualLayerNorm`. |

---

## 3. Track C — Optimizer, Multi-Task & Draft/Sense (`Draft v3.5` & `Sense v3`) Audit

**Papers Audited**: `NorMuon (2510.05491)`, `FAMO (2306.03792)`, `TAM (2206.12917)`, `OptComp-GNN (2506.10577)`, `NetTAG (2504.09260)`.  
**Code Audited**: `src/pipelines/next6/common/optimizers.py`, `src/pipelines/next6/draft_sense/{train_draft_v34_next6.py, train_sense_v26_next6.py}`, `src/core/draft/{v3_src/sch_models.py, v4_sch_features.py}`, `src/core/sense/src/{model_v2.py, schema.py, graph_features.py}`.

### Verified-Exact Primitives (Keep As-Is)
- `NorMuon` core math (`optimizers.py:67-149`): standard EMA momentum (no Nesterov), FP32 5-step NS5 `(3.4445, -4.7750, 2.0315)` + transpose, post-NS5 row-wise `mean(dim=1)` `v_row`, exact RMS-match scaling `0.2 * lr * sqrt(m*n) / ||O_hat||_F`, and decoupled `lr * wd`.
- `FAMO` Eq. (11) `c_t` & `delta` sign (`optimizers.py:249-278`), `TAM` Eq. (5)–(8) negative logit-margin signs (`train_sense_v26_next6.py:125-138, 240`), and `OptComp` symmetric `[ha+hb, |ha-hb|]` readout (`L201`).

### Mandatory V4 Patch Table (`Draft v3.5`, `Sense v3`, `optimizers.py`)

| ID | Severity | File & Lines | Exact Bug / Drift vs HTML Paper | Required V4 Fix |
| :---: | :---: | :--- | :--- | :--- |
| **`O1`** | **`P0-Bug`** | `V4_SCHEMATIC_TRAIN_SERVE_SPEC.md:115` + `sch_models.py:159-265` | `x_in = cat([node_feats, pin_side_feats])` shifts `pin_side_feats` (`44:56→52:64`) AND expands **ALL 6 matrices** (`input_proj` + all 5 head `*_fc1.weight`!) AND `slot_target[6:8]` changes scale (`8→12` grids)! | Write `expand_draft_v34_to_v35_ckpt()` shifting `pin_side` cols & zeroing the 8 inserted cols in all 6 matrices + scaling `slot_fc2.{weight,bias}[6:8]` by `8/12`. Assert step-0 `max_abs_diff < 1e-6` vs `v34`! |
| **`O2`** | **`P0-Bug`** | `train_draft_v34_next6.py:389 vs 405`; `train_sense_v26_next6.py:510 vs 535` | FAMO pre-step uses `edge_drop=0.12/0.06` + random Dropout; post-step uses `edge_drop=0.0` + new Dropout → `100×` fake positive `delta` crushed `blk`/`flow` `2.7×–3.1×`! | Compute pre- & post-step FAMO probe losses with **identical `adj_in` mask & deterministic dropout** (or `eval()` probe); **disable FAMO on Track A FT**! |
| **`O3`** | **`P0-Bug`** | `optimizers.py:283-286` | `PriorSafeFAMO.update()` uses unmasked `z` when `mask[j]=False` → leaks `-z[j]*(z^T delta)` into inactive tasks. | Use masked renormalized `z_act` in Jacobian and zero `grad_xi` on `~mask`. |
| **`O4`** | **`P0-Bug`** | `train_sense_v26_next6.py:80-81,424` | `a_pp_full = a0@a0 + a0@a3@a0 + 0.25*a1@a1` already has `2..5` on diagonal before `+ np.eye` → `3–5×` self-loop inflation crushed TAM margin to `0.072`; plus `c_global` computed on duplicated `train_pool`. | Zero diagonal of `a_pp` before `+ np.eye`, binarize/cap off-diagonal at `1.0`, and compute `c_global` on **deduplicated** `k_tr + ad_tr + jlc_tr`. |
| **`O5`** | **`P0-Bug`** | `train_sense_v26_next6.py:185-192` | `OptComp-Lite` zeroes `gv` in row-normalized `adj_m` without renormalizing `inc` rows (row-sum `<1` shortcut leak!) AND leaves `gv` unmasked in `attn_mask` & `mean_h`. | Renormalize `adj_m` rows after masking `gv`, set `attn_mask_m[:, gv] = -1e4`, exclude `gv` from `mean_h`, and sample 2 non-GND nets when `len(inc)>2`. |
| **`O6`** | **`P0-Bug`** | `train_sense_v26_next6.py:253-256` | Dead compute: runs full `S25.compute_gt_multitask_loss_v25(...)` every step and discards `parts_v25`. | Delete lines `253–256`. |
| **`O7`** | **`P0-Risk`** | V4 Dual-Track Policy (`Draft v3.5` & `Sense v3`) | Applying `NorMuon` to pretrained or partially zero-init `[old \| 0_new]` matrices causes full-rank spectral noise amplification, step-1 shock, and shared `v_row` across old/new cols. | Enforce **pure `AdamW`** on **Track A (`Next6 FT`)** (higher differential LR on new `44:52` cols & `slot_fc*`); reserve **`HybridNorMuonAdamW`** strictly for **Track B (`From-Scratch`)**! |
| **`O8`** | `P1-Drift` | `optimizers.py:42-57` | `allow_fc1=True` leaks unembedding layer `graph_fc1.weight` (`[64,256]`) and raw-input-skip head `*_fc1.weight` into NorMuon (violating `2510.05491` Sec. 2.2). | Exclude `"graph_fc1"` unconditionally; default `allow_fc1=False` on all heads (`score_fc1`, `block/flow/pin/net/slot_fc1`, `role/own/prior_fc1`). |
| **`O9`** | `P1-Drift` | `train_sense_v26_next6.py:207-212` vs `304` | Passive-deleted InfoNCE pushes identical-topology & duplicated batch subcircuits apart, directly fighting `loss_emb`. | Replace with **NetTAG Eq. (7) Cross-Stage InfoNCE** (`emb_pcb` ↔ `emb_paired`) + mask false negatives where `cos(hist_i, hist_j) > 0.95` or same `board_id`. |
| **`O10`** | `P1-Drift` | `optimizers.py:243-246`, Draft/Sense FAMO | `min_losses=0` ignores smoothed-CE entropy floor (`0.18–0.28`), and `1/d_i` starves `role` (`0.73→0.28`) & `slot` (`2.6%`). | Pass theoretical entropy floors `min_losses` + floor clamp `z_i >= 0.5 * prior_i` (Sense `role >= 0.55`) in Track B Scratch; disable FAMO on Track A FT. |
| **`O11`** | `P1-Drift` | `train_sense_v26_next6.py:246-249,549-578` | Triple suppression of `diff_pair_leg` (TAM + Focal + `hn_w=0.08` + Stage-2 TAM) collapsed `ad_val`/`jlc_val` F1 by `-20.7/-15.2 pp`. | Cut `hn_w: 0.08 → 0.03` on V4 gold labels, turn **OFF** TAM in Stage-2 Head FT, and set Scratch `dropout=0.16, epochs=36`. |
| **`O12`** | `P2-Tuning` | `optimizers.py:146`, `train_sense_v26_next6.py:436` | `o_hat.norm().item()` causes ~50 CUDA-CPU syncs/step; single shared LR for Muon/Adam; 1-layer `aux_role_cnt` on unit sphere. | Use on-device tensor scaling (`o_hat * scale`); support separate `lr_muon`/`wd_muon`; upgrade `aux_role_cnt` to 2-layer `SiLU` MLP. |

---

## 4. V4 Dual-Track Training Contract (Locked for Tonight's Colab Wave)

All 4 V4 model lines compete **Track A (`Next6 FT`, pure `AdamW`, FAMO OFF)** vs **Track B (`From-Scratch`, `HybridNorMuonAdamW` with `allow_fc1=False` & on-device scaling, fixed-probe `PriorSafeFAMO`)** under clean `src/pipelines/v4/` scripts inheriting all 17 `P0-Bug` + `P1-Drift` patches above, with outputs cleanly staged under `E:\oxme\models\v4_runs\` and promoted to `releases/apache2_permissive/` only after passing locked holdout, `ext45` OOD, `CAD Probe AUC <= 0.60`, `Engine Probe AUC <= 0.60`, and real Windows Rust `VERIFY_V1` `blind_200`.
