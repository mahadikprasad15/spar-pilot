# Sparse Rewiring on Offline GRPO — Working Design

**Status:** `ready-for-agent` — core design decisions (`OG-D1`–`OG-D5`, `OG-D9`) confirmed by the user on 2026-12-05; Rank 0 dropped; `read_lr = 1.5e-3` locked; synced to `research-hub/tracks/gsm8k-spar/02-offline-grpo-sparse-rewiring/DESIGN.md`. No paid GPU job, RunPod launch, or HF upload is authorized by this document alone.
**Date:** 2026-12-05
**Parent experiments & verified artifacts:**
- Dense Offline GRPO (`offline-grpo-v1`, `Prasadmahadik/spar-offline-grpo-v1`, `checkpoint-64` sha256 `6601551812ab754ccf35c0fbd5f6cf181786636683e9367b24c4f92451a1c93f`)
- Dense Online GRPO (`pilot4-grpo-fp32-v1-arm-v1`, `checkpoint-64` sha256 `70d2d56cd4636933020b107d6fb344ed451bc879b4a694e725c8608181f07226`)
- Gold SFT Sparse Rewiring (`sparse-gold-sft-r0-1`, `sparse-gold-sft-r1-1`; `.scratch/sparse-rewiring-gsm8k/{design.md,decision-log.md,spec.md}`)
- Sampling SFT `k = 2` Sparse Rewiring (`sparse-k2-sft-r1-matched-s42`, `sparse-k2-sft-r1-scaled-s42/s43`; `.scratch/sparse-rewiring-sampling-k2/{design.md,spec.md}`)
- Unified Monograph & Multi-Lens Interpretation (`docs/spar-sparse-rewiring-monograph.html`)
- Engineering Lessons (`docs/agents/experiment-lessons.md`), ADR 0021 (IEEE runtime), ADR 0024 (A100-80GB sparse training)

---

## 1. Purpose and Scientific Questions

Across our four completed sparse-rewiring SFT production runs on `Qwen/Qwen2.5-1.5B-Instruct` (`250,880` candidate MLP neurons, frozen `down_proj`, Hard-Concrete $L_0$ gates over `gate_proj` + `up_proj` read perturbations), **11–20 neurons (0.004%–0.008%)** recovered **91.1%–94.4%** of dense Rank-1 LoRA's held-out CE gain:
- **Gold SFT (`λ = 6.0e-4`):** R0 (12n, `read_lr = 3e-4`) and R1 (11n, `read_lr = 3e-3`) shared a 5-neuron mid-late formatting/EOS core and reproduced Gold's −14 pp `val128` accuracy drop (`80.5% → 67.2% / 66.4%`) and length compression (`220 → 128–132` tok).
- **Sampling SFT `k = 2` (`λ = 1.543e-4` after Run A's 3-neuron gate at `6.0e-4`):** R1 `s42` (19n) and `s43` (20n) lifted `cohort150` to `74.7%` / `70.7%` (`val128` `85.9%` / `84.4%`, len `270–280` tok), matching or beating Dense `k = 2` LoRA (`72.0%`), with **2 of 3 shared L27 neurons (`L27 #8276`, `L27 #8524`) independently overlapping Dense Offline GRPO's C-attribution `global64`** (plus Gold R0's `L27 #7926`).

Meanwhile, **Dense Offline GRPO** (`72.7%` on `cohort150`, len `~225` tok) and **Dense Online GRPO** (`76.0%` on `cohort150`, len `223.3` tok) both achieve higher GSM8K accuracy *without* Gold's length collapse and *without* `k = 2`'s `+55` tok verbosity inflation—yet first-order C-attribution (`c-production-1`) failed to localize causal GRPO neurons (`0.0 pp` greedy ablation change, split-half $\rho = 0.003$).

This experiment replaces SFT's cross-entropy objective with **Offline GRPO** on the exact sealed 512 × 8 untuned pool (`offline-grpo.training-pool`), holding the Hard-Concrete sparse-rewiring architecture (`RewireMLP`, frozen `down_proj`, FP32 IEEE, A100-80GB) fixed.

**Core questions tested:**
1. **Can sparse neuron rewiring recover Dense Offline GRPO's `+4.7 pp` `cohort150` gain** (`68.0% → 72.7%`) while preserving base length (`~216–225` tok), using $O(10\text{–}30)$ rewired MLP neurons?
2. **Positive + Negative RL signal vs. Positive-Only SFT:** Because Offline GRPO uses negative group advantages ($\hat{A}_i < 0$) on failing draws in addition to positive advantages ($\hat{A}_i > 0$), does it recruit a distinct population of **inhibitory / anti-failure neurons** compared to Sampling SFT `k = 2` (positive-only) and Gold SFT (external style)?
3. **Cross-arm & C-attribution convergence:** Do Offline GRPO's sparse survivors recover `L27 #8276`, `L27 #8524`, `L27 #7926`, or earlier mid-layer reasoning/routing circuits—and how does pairwise survivor overlap compare across `(Gold SFT, Sampling SFT k=2, Offline GRPO)`?
4. **Within-method seed stability on RL:** Across two independent Rank-1 seeds (`seed 42` + `seed 43`) at the validated $\lambda^*$, what fraction of Offline GRPO's survivors form a repeatable core vs. seed-specific substitutes (directly comparable to Sampling SFT `k = 2`'s 5-neuron core across `s42`/`s43`)? *(Rank 0 is out of scope per `OG-D4` `[user 2026-12-05]`.)*

---

## 2. Lessons Carried Over from the Four SFT Variants & Existing Codebase

Every engineering and optimization choice below is directly constrained by measured results in `spar-pilot`:

| Evidence Source | Measured Finding / Failure | Design Consequence for Sparse Offline GRPO |
| :--- | :--- | :--- |
| **Gold R0 LR probes** (`decision-log.md` D1; `experiment-lessons.md` 2026-11-25) | Rank 0 trains `770.7M` full-row params vs. Rank 1's `0.59M`. At `3e-3` (Max's R4 LR), R0 overfits; at `3e-4` with premature step-12 freeze, R0 collapsed (`103/128 → 12/128`), which was initially misattributed to LR. On the full 1,024-step schedule, **`R0 @ 3e-4`** and **`R1 @ 3e-3`** tracked cleanly (`12n / 94.4% CE` vs `11n / 91.1% CE`). | Keep **`read_lr = 3.0e-3` for R1** and **`read_lr = 3.0e-4` for R0** as starting anchors—but **lower/check for RL gradient variance** (`OG-D5`: R1 `1.0e-3` or `3.0e-3` verified in Stage-1/smoke; R0 `1.0e-4`–`3.0e-4` only *after* R1 validates $\lambda^*$). Never judge an LR from an early frozen-mask eval. |
| **Gold 64-step gate drain** (`experiment-lessons.md` 2026-11-25) | Under `mask_lr = 0.1`, all `250,880` gates drain together early (`218k → 131k → 11.1k` expected-on at steps `16/32/64`; `0–3` deterministic open gates at step 64). Survivors re-emerge between steps `128–672`. | **Judge early health by `expected_active` and training objective, NEVER by step-64 deterministic eval.** Keep `cohort150` evaluation at **final step `1,024` only** (D12). |
| **Sampling SFT `k = 2` Run A → Run B** (`k2 design.md` §4; monograph §3) | `k = 2` had `3.89×` smaller held-out CE headroom than Gold (`0.0457` vs `0.1777` nats). Gold's `λ = 6.0e-4` collapsed `k = 2` Run A to **3 survivors**, triggering the pre-registered **`< 4` gate (`K2-D1`)**. Scaling `λ_k2 = 6e-4 × (0.0457 / 0.1777) = 1.543e-4` immediately hit **19 & 20 survivors** across 2 seeds with `91.8%` CE recovery! | **Do not blindly start Offline GRPO at `λ = 6.0e-4`.** Measure Dense Offline GRPO's exact **held-out RL surrogate headroom $\Delta\mathcal{J}_{\text{off-GRPO}}$** in Stage 1 on a sealed `val128` untuned pool, and scale $\lambda$ from the exact same `0.1777` Gold anchor (`OG-D2`), with a **two-sided survival gate `[4, 40]`** (`OG-D3`). |
| **Gold R0 storage & K2 replication strategy** (`K2-D2`; ADR 0024) | Rank 0 checkpoints are `3.1 GB` each (`~34 GB` for 11 ckpts) vs. `~37 MB` for Rank 1, and R0/R1 shared 5/11 core neurons with nearly identical CE recovery. In `k = 2`, scouting `seed 42` first saved a wasted `seed 43` run on collapsed Run A. | **Drop Rank 0; run Rank 1 only.** Phase-gate **R1 `seed 42`** first to validate $\lambda^*$ (`[4, 40]` survivors), then run **R1 `seed 43`** on the validated $\lambda^*$ (`OG-D4` `[user 2026-12-05]`). |
| **Pod / Runtime / Provenance Lessons** (`experiment-lessons.md` 2026-11-16–25) | `HF_HOME` on `sl-0` returns 0-byte downloads; `shutil.copy2` fails `utime` on `sl-0`; `HF_HUB_ENABLE_HF_TRANSFER=1` crashes; PyYAML reads `6e-4` as str; `CUBLAS_WORKSPACE_CONFIG` + `set_ieee_precision()` required; closing records must be written before Pod stop. | Inherit `RewireBackend`, `c_attribution_chain.Chain`, `rewire_checkpoint`, and `sparse_rewiring_k2_plan`'s full executable-tree digest + strict YAML float validation (`6.0e-4`) unchanged. |

---

## 3. Code Audit: What Exists vs. What Must Change

### 3.1 Existing Code Reused Directly (Zero or Minimal Modification)

| Module | What Is Reused | Notes |
| :--- | :--- | :--- |
| `pilot_eval/rewire_module.py` | `RewireMLP`, `install`, `modules`, `set_gate`, `off`, `trainable_parameters`, `zero_change`, `parameter_counts` | Already supports both `rank=0` and `rank=1`, frozen `down_proj`, and `rm.off(model)` base-reference context (replaces PEFT's `disable_adapter()` cleanly without PEFT's unfreezing bug!). |
| `pilot_eval/hard_concrete.py` | `SharedMaskCache` (including `set_group_u`), `expected_active`, `deterministic_gate`, `freeze_log_alpha`, `count_gates`, `export_survivors`, `seal_survivor_export` | Already supports arbitrary `group_size`, `set_group_u` for exact replay, and binary hardening at step 960. |
| `pilot_eval/offline_grpo_pool.py` | `load_pool` / verified `windows.json` schema (`512` questions × `8` ordered draws = `4,096` draws in 64 eight-prompt windows) | Reuses the exact verified `offline-grpo-v1` training pool (`Prasadmahadik/spar-offline-grpo-v1`) with `input_ids`, `generated_token_ids`, `completion_mask`, `reward_v3`, `capped`, and provenance intact. |
| `pilot_eval/grpo_algorithm.py` | `group_advantages(rewards)` (`ddof=1, eps=1e-4`) | Exact group-relative advantage formula matching both Online and Offline Dense GRPO. |
| `pilot_eval/rewire_checkpoint.py`, `rewire_dynamics.py`, `rewire_evaluation.py`, `rewire_chain.py`, `c_attribution_chain.py` | `CheckpointSink`, `SettleTracker`, `step_dynamics_row`, greedy `val128` / `cohort150` eval (`flexible-v3`, `cap=1024`), `RewireBackend`, `seal_arm_evidence`, `Chain` | Preserves full provenance, crash-restart determinism, and `sl-0` / HF backup verification. |
| `scripts/extract_survivor_shifts.py`, `notebooks/decode_down_proj.py`, `notebooks/build_down_proj_report.py` | Stage 4 multi-lens `down_proj` decoding (`Logit`, `J-Lens`, `J++`, `R-Lens`) + `val128` activation-shift sign ($\Delta a_j$) | Works out-of-the-box on any sealed final sparse checkpoint. |

### 3.2 Why Existing `GRPOWindow` and `train_rewire` Cannot Be Used As-Is

1. `pilot_eval/grpo_algorithm.py::GRPOWindow` refuses non-LoRA trainable parameters (`if any('lora_' not in n ...)`), requires `trl==0.26.2`, and computes **unweighted DAPO** (`old_per_token_logps=None`, `beta=0.0`, `num_iterations=1`) designed only for **64 steps (1 epoch)** at `lr = 1e-4`.
2. `pilot_eval/rewire_training.py::train_rewire` hardcodes single-sequence SFT `sft_backend.completion_loss` (CE loss on `labels`) and does not accept 8-prompt × 8-draw GRPO windows, reference log-probs $\ln \mu$, group advantages $\hat{A}_i$, or RL surrogate metrics.

---

## 4. Mathematical Design: Addressing All Four Hard-Concrete + GRPO Clashes

### Critical Discovery from Auditing `grpo_algorithm.py` (Multi-Epoch Instability)
In `spar-pilot`, Dense Offline GRPO ran **unweighted** DAPO for **1 epoch (64 steps)**:
$$
\mathcal{L}_{\text{unweighted}} = -\frac{1}{\sum_{i=1}^{64} |o_i|} \sum_{i=1}^{64} \sum_{t=1}^{|o_i|} \hat{A}_i \ln \pi(o_{i,t} \mid q_i, o_{i,<t})
$$
**Why unweighted DAPO fails catastrophically over 16 epochs (1,024 steps) with Hard Concrete:**
- For any losing draw ($\hat{A}_i < 0$), $-\hat{A}_i \ln \pi = +|\hat{A}_i| \ln \pi$ is **unbounded below** ($-\infty$ as $\pi \to 0$). Over 16 passes over the same fixed pool at Rank-1 `read_lr ~ 1e-3–3e-3`, driving a single losing token toward $\pi \to 0$ yields $-\infty$ loss, blowing up logits and completely swamping the finite $L_0$ penalty $\lambda \sum_j \mathbb{P}(z_j > 0)$.
- Conversely, **standard PPO clipping** `min(rho*A, clip(rho, 0.8, 1.2)*A)` sets $\nabla_z \mathcal{L} = 0$ the instant $\rho$ crosses `1.2`, muting Force 2 while $\lambda L_0$ keeps pruning active gates (**Clash #2: Clipped Silence**).
- Furthermore, **two-sided detached CISPO** `detach(clip(rho, 0.8, 1.2)) * A * log_p` would keep a floor of `0.8` on losers as $\pi \to 0$, which is *still* unbounded below ($+0.8 |\hat{A}_i| \ln \pi \to -\infty$)!

### Solution: One-Sided Upper-Truncated Detached Importance Weighting ("TIS-CISPO")
Precompute once (before step 1, under `with rm.off(model), torch.inference_mode():`, verified finite and hashed) the untuned generating-policy token log-probabilities $\ln \mu(o_{i,t})$ for all `4,096` draws in the sealed pool. At each step with live rewired log-probabilities $\ln \pi_{\theta, z}(o_{i,t})$:
$$
\rho_{i,t} = \exp\!\Big(\ln \pi_{\theta, z}(o_{i,t}) - \ln \mu(o_{i,t})\Big), \qquad
w_{i,t} = \mathrm{detach}\!\Big(\min(\rho_{i,t},\; C)\Big) \in [0,\; C]
$$
$$
\mathcal{L}_{\text{PG}}(\theta, z) = -\frac{1}{D_{\text{step}}} \sum_{i=1}^{64} \sum_{t=1}^{|o_i|} w_{i,t}\, \hat{A}_i\, \ln \pi_{\theta, z}(o_{i,t})
$$
with default upper cap **$C = 2.0$** (`OG-D1`, matching standard TIS-2; `1.2` as tighter sensitivity option) and optional non-negative Schulman $k_3$ KL anchor $\beta_{\text{KL}} D_{\text{KL}}(\pi_{\theta, z} \,\|\, \mu)$ (default `beta_kl = 0.0` to match Dense Offline GRPO's `beta = 0.0`).

**Why this single equation resolves Clash #2 and multi-epoch unboundedness simultaneously:**
1. **Exact Step-1 Parity:** At step 1 ($\pi_{\theta, z} = \mu \implies \rho_{i,t} \equiv 1.0 \le C$), $w_{i,t} = 1.0$ identically—so the step-1 gradient equals `offline_grpo_diagnostics.independent_push` bit-for-bit!
2. **No Clipped Silence on Winners ($\hat{A}_i > 0$):** Above $\rho > C$, $w_{i,t}$ caps safely at $C$ (preventing gradient explosion) while $\nabla_z \ln \pi_{\theta, z}$ remains non-zero until $\pi \to 1$, so winning neurons keep paying their Hard-Concrete rent $\lambda$.
3. **Bounded & Smooth on Losers ($\hat{A}_i < 0$):** As $\pi \to 0$, $w_{i,t} = \rho_{i,t} = \pi / \mu \to 0$, so the gradient $w_{i,t} |\hat{A}_i| \nabla \ln \pi = \frac{|\hat{A}_i|}{\mu}\nabla \pi$ vanishes smoothly as $\pi \to 0$ (matching the exact gradient of the lower-bounded surrogate $+\min(\rho, C)|\hat{A}_i| \ge 0$). Neither logits nor loss can diverge to $-\infty$ over 16 epochs, and gradients never abruptly cut off at $\rho = 0.8$.

### Summary of All Four Clashes & Their Exact Resolution in Offline vs. Online GRPO

| Clash | Status in **Offline GRPO** (This Spec) | Forward-Compatibility Seam for **Online GRPO** (Later) |
| :--- | :--- | :--- |
| **1. Rollout–Update Mask Mismatch (Broken Odometer)** | **Not triggered** (fixed pool generated by $\mu$ with no gates). Still draw **1 shared `u` per 4 prompt groups (32 draws) = 2 draws/step** so all 8 draws of every prompt share the exact same `z` and match Gold/`k=2`'s 2-draws/step noise level! | `WindowSource.next_window(step, model, mask_cache)` seam: Offline draws `u` during backward; future Online simply draws `u` *before* `model.generate()` and replays the same cached `u` during backward via `SharedMaskCache.set_group_u()`. |
| **2. Clipped Silence & Multi-Epoch Negative Blowup** | Solved by **One-Sided TIS-CISPO** (`w = detach(min(rho, C))`, `C = 2.0`), with $\ln \mu$ precomputed once under `rm.off(model)` and `logratio` + `clip_frac` logged every step. | Works identically in Online GRPO by replacing precomputed $\ln \mu$ with `log_pi_old` recorded under the same `u` (and `rho = 1` if `num_iterations = 1`). |
| **3. Dead-Group / Mastery Dilution & Hardening Gap** | (a) Keep **3-Act Schedule** (`1,024` steps, warmup `20`, cosine to `0`, freeze `z_det > 0` after step `960`, steps `961–1024` frozen-mask polish); (b) **Scale $\lambda$ by step active-group fraction** $\lambda_{\text{step}} = \lambda \cdot \mathbf{1}[f_{\text{active}} > 0]$ (or ratio to pool mean active fraction $\bar{f}_{\text{active}}$) so windows with unusually many dead groups don't over-prune; (c) **Exact zero-advantage skip:** skip forward/backward on draws with `advantage == 0` (dead groups) while keeping the fixed denominator $D_{\text{const}}$ — bit-for-bit identical gradients, ~35–50% faster! | Online GRPO simply passes live `f_active` per step (`lambda_eff = lambda * (f_active / f_active_ref)` or DAPO dynamic resampling of dead groups) into the exact same loop! |
| **4. Variable-Length Dilution Bias (Dr. GRPO)** | Replace variable window token count $\sum_{i=1}^{64} |o_i|$ with a **fixed constant denominator $D_{\text{const}}$** equal to the sealed pool's mean tokens per 8-prompt window ($\bar{T}_{\text{pool}}$, computed once from `windows.json`). Preserves exact average gradient scale vs. DAPO while ensuring surgical 2-token reasoning triggers get identical signal regardless of surrounding answer length! *(For `step == 1` `window1_push` verification only, assert against independent push under the exact same $D_{\text{const}}$.)* | Identical `D_const` constant works unchanged in Online GRPO (`64 * mean_completion_tokens` or `64 * 256`). |

---

## 5. How Close Is Online GRPO Code to Offline GRPO? (Clean Seam, Zero Bloat)

To avoid over-engineering now while making Online GRPO a small drop-in later, we isolate **only one interface boundary** inside the new `pilot_eval/rewire_grpo_training.py`:

```python
# Minimal shared training boundary (Offline now; Online plugs in later with ~150 lines)
class GRPOWindowSource(Protocol):
    def get_window(
        self, step: int, model: nn.Module, mask_cache: SharedMaskCache,
    ) -> GRPOWindowBatch:
        """Return 8 prompts x 8 draws with token IDs, advantages, ref log-probs, and mask groups."""
```

- **Offline GRPO (`OfflinePoolWindowSource`, implemented now):** Indexes the pre-planned 1,024-step window schedule over the sealed 512 × 8 pool + cached `log_mu`. Does **not** touch `model.generate()`.
- **Online GRPO (`OnlineRolloutWindowSource`, deferred — NOT implemented now):** Later adds only live rollout generation under `mask_cache.draw_group()` per half-window + `_score()` + `group_advantages()` + optional dynamic dead-group filtering. Roughly **85–90% of the pipeline** (module, cache, TIS-CISPO loss, optimizer, scheduler, checkpoints, qualification, chain, eval, Stage 4 multi-lens analysis) is reused untouched.

---

## 6. Headroom-Based $\lambda$ Calibration & Staged Rank / Seed Strategy

### 6.1 Generalizing Your `k = 2` CE-Ratio Law to Offline GRPO
In `k = 2`, $\lambda$ was derived prior to training from Stage 1's held-out `val128` headroom ratio:
$$
\lambda_{k=2} = 6.0 \times 10^{-4} \times \frac{\Delta\text{CE}_{k=2}}{0.1777} = 1.5433 \times 10^{-4}
$$
For Offline GRPO, define the **exact RL analogue of held-out CE headroom** on a one-time sealed **`val128` untuned GRPO pool** (`128` `gsm8k-train-val128` questions × `8` draws at `T = 1.0, top_p = 1.0, top_k = 0, cap = 1024`, exact Pilot-4 / Offline-GRPO decoding recipe — `1,024` draws total, ~5–8 min on A100):
$$
\mathcal{J}_{\text{TIS}}(\pi;\, \mathcal{P}_{\text{val128}}) = \frac{1}{N_{\text{tok}}(\mathcal{P}_{\text{val128}})} \sum_{(q, o_i) \in \mathcal{P}_{\text{val128}}} \sum_{t=1}^{|o_i|} \min\!\left(\frac{\pi(o_{i,t})}{\mu(o_{i,t})},\; C\right) \hat{A}_i
$$
Measure two points on $\mathcal{P}_{\text{val128}}$ in Stage 1 (IEEE FP32):
1. **Untuned Base ($\mu$, step 0):** $\mathcal{J}_0 = \mathcal{J}_{\text{TIS}}(\mu)$ (near $0$; exact value recorded) + greedy `val128` (`80.5%`) & `cohort150` (`68.0%`).
2. **Dense Offline GRPO (`checkpoint-64`, `sha256: 66015518...`):** $\mathcal{J}_{\text{dense}} = \mathcal{J}_{\text{TIS}}(\pi_{\text{dense-off}})$ + greedy `val128` (not yet measured!) & `cohort150` (`72.7%`).

Because $\rho \approx 1 + \Delta \ln \pi$, $\Delta\mathcal{J}_{\text{off-GRPO}} = \mathcal{J}_{\text{dense}} - \mathcal{J}_0$ has **exact units of advantage-weighted nats per token**—matching $\Delta\text{CE}$'s units directly! Thus:
$$
\lambda_{\text{scaled}}^{\text{off-GRPO}} = 6.0 \times 10^{-4} \times \frac{\Delta\mathcal{J}_{\text{off-GRPO}}}{0.1777}
$$
*(Safety floor & cross-check: Stage 1 also records `mean(|grad_log_alpha|)` at step 0 and the empirical 99.99th-percentile single-neuron push on the training pool, and refuses a degenerate $\Delta\mathcal{J}_{\text{off-GRPO}} \le 0$ rather than running with invalid $\lambda$.)*

### 6.2 Staged Scout & 2-Seed Rank-1 Plan (`OG-D4` `[user 2026-12-05]`)

**Approved `[user 2026-12-05]`:** Rank 1 only (no Rank 0), using a **two-phase gated funnel** matching Sampling SFT `k = 2`:

```text
Stage 1 (GPU, ~15 min): Seal val128-grpo-pool (128×8) + Reference Bar (Untuned vs Dense Offline GRPO ckpt-64)
  └─ Compute ΔJ_off_GRPO and pre-registered λ_scaled (sealed in references/offline_grpo_headroom.json)

Stage 2 (GPU, Scout — Rank 1, seed 42 ONLY, ~1.7–2.8 h, ~70 MB total artifacts):
  └─ Run A: sparse-offgrpo-r1-scaled-s42 at λ = λ_scaled
  └─ Two-Sided Survival Gate (OG-D3):
       • 4 ≤ survivors ≤ 40  ──▶  λ* = λ_scaled VALIDATED → go to Stage 3!
       • survivors < 4       ──▶  Conditional Run B1: R1 s42 at λ = λ_scaled / 3.0
       • survivors > 40      ──▶  Conditional Run B2: R1 s42 at λ = λ_scaled * 3.0

Stage 3 (GPU, Replication on validated λ* ONLY):
  └─ Arm 2: Rank 1, seed 43 (sparse-offgrpo-r1-*-s43, ~70 MB total artifacts)
            → within-method seed stability & repeatable core Jaccard (apples-to-apples with k=2 s42/s43!)

Stage 4 (Separate Post-Hoc Analysis — same multi-lens down_proj & Δa_j pipeline):
  └─ Decode Offline GRPO survivors (Logit, J-Lens, J++, R-Lens), Δa_j on val128,
     3-way overlap (Gold SFT vs Sampling k=2 vs Offline GRPO), and C-attribution global64 comparison.
```

**Why this funnel works:**
1. If $\lambda_{\text{scaled}}$ collapses (`< 4` survivors, like `k = 2` Run A) or under-prunes (`> 40` survivors), you only spent **1 Rank-1 scout** (~70 MB total) before adjusting $\lambda$.
2. Once $\lambda^*$ passes `[4, 40]`, adding **R1 `seed 43`** cleanly isolates the repeatable Offline-GRPO core from seed-specific synonyms—at `< 160 MB` total HF footprint for the entire experiment!

---

## 7. Compute, Throughput & HF Storage Budget (A100-80GB, FP32 IEEE)

- **Compute:** Each Offline GRPO window has `8` prompts × `8` draws = `64` completions (~`225` tok mean + `~115` prompt tok $\approx 340$ tok/seq). Skipping `advantage == 0` draws from dead groups (~35–45% of untuned GSM8K groups) cuts live forward/backward sequences to **~35–42 draws/step** (~`12k–14k` tokens/step, ~4.5× `k = 2`). Microbatching up to `microbatch_draws = 4` (or `8`, gated by qualification singleton-vs-batched parity $\le 10^{-3}$) puts A100-80GB runtime at **~6–10 s/step** (`1,024` steps $\approx$ **1.7–2.8 h per Rank-1 seed**). Exact peak memory & timing are measured in Qualification (4 disposable steps, `memory_fraction <= 0.80`) before production.
- **HF Storage (Rank 1 only — complete artifact set):**
  - 11 Rank-1 checkpoints (`read_factors` 2.35 MB + `log_alpha` 1.00 MB + seal ~0.1 MB each): **`~37 MB / seed`**
  - 65 FP16 gate-trace snapshots (`masks/trace/*.npz`, every 16 steps): **`~25–32 MB / seed`**
  - Step/validation/settle/hardening logs + plan & seals: **`~1–2 MB / seed`**
  - Greedy JSONL responses (11 × 128 `val128` + 1 × 150 `cohort150`): **`~2–4 MB / seed`**
  - Stage-1 `val128-grpo-pool.json` + headroom reference bar (shared): **`~3–5 MB`**
  - Stage-4 survivor JSONs + `val128` $\Delta a_j$ shifts: **`< 0.5 MB / seed`**
  - **Grand total (Stage 1 + R1 `s42` + R1 `s43`):** **`~140–160 MB`** (~210 MB if a Run B scout is also saved).

---

## 8. Decisions Log (Approved & Remaining Open Items)

- **`OG-D1` (`[user 2026-12-05]` Approved — Loss formula & cap):** Use **One-Sided TIS-CISPO** (`w = detach(min(rho, C))`, **`C = 2.0`**, **`beta_kl = 0.0`**) with precomputed frozen $\ln \mu$ from `rm.off(model)` to prevent 16-epoch negative-advantage blowup while avoiding Clipped Silence on winners.
- **`OG-D2` (`[user 2026-12-05]` Approved — $\lambda$ calibration):** Start Run A scout directly at Stage 1's **headroom-scaled $\lambda_{\text{scaled}} = 6.0\times 10^{-4} \cdot (\Delta\mathcal{J}_{\text{off-GRPO}} / 0.1777)$** measured on a sealed `val128` untuned GRPO pool (`128 × 8` draws).
- **`OG-D3` (`[user 2026-12-05]` Approved — Two-sided survival gate):** Pass if final binary survivors $\in [4, 40]$. If `< 4`, trigger Run B1 at $\lambda_{\text{scaled}} / 3.0$; if `> 40`, trigger Run B2 at $\lambda_{\text{scaled}} \times 3.0$.
- **`OG-D4` (`[user 2026-12-05]` Approved — Rank-1 Staged Scout, no Rank 0):** Run **Rank 1 `seed 42` scout first** $\to$ once $\lambda^*$ passes `[4, 40]`, run **Rank 1 `seed 43`** at $\lambda^*$. **Rank 0 is dropped** from this experiment.
- **`OG-D5` (`[user 2026-12-05]` Approved — R1 Read LR):** **`read_lr = 1.5e-3`** (half of SFT's `3.0e-3`, sitting squarely inside the proven `1e-3`–`3e-3` low-rank playbook window to buffer RL variance while outrunning `mask_lr = 0.1` drain; paired with `clip_norm = 1.0` and `C = 2.0`).
- **`OG-D6` (`[proposed]` — Denominator & dead groups):** Fixed constant denominator $D_{\text{const}} = \bar{T}_{\text{pool}}$ (mean tokens per 8-prompt window across the sealed 512 × 8 pool), skip zero-advantage draws during backward (exact gradient identity), and scale $\lambda_{\text{step}} = \lambda \cdot \mathbf{1}[f_{\text{active}} > 0]$.
- **`OG-D7` (`[proposed]` — Epochs 2–16 window order & schedule):** Fixed **`1,024` steps (16 epochs × 64 windows)**, epoch 1 in exact dense Offline GRPO window order, epochs 2–16 reshuffle the 512 questions into 64 eight-question windows with `random.Random(data_order_base + epoch - 1)`, warmup `20`, cosine to `0`, freeze `z_det > 0` after step `960`.
- **`OG-D8` (`[proposed]` — Mask & draw microbatching):** `prompts_per_mask = 4` (2 mask draws/step, keeping all 8 draws of each prompt under one `z`); `microbatch_draws = 4` (or `8`, gated by qualification singleton-vs-batched parity check).
- **`OG-D9` (`[user 2026-12-05]` Approved — Dedicated Sparse-Rewiring HF Storage):** Save **all** Rank-1 artifacts (`~70 MB/seed`, `~150 MB` total) on `A100-80GB` + `sl-0` (`disk.min_free_gb = 20`, `container_total_gb = 80`) to a clean dedicated private HF dataset repo **`Prasadmahadik/spar-sparse-rewiring-artifacts`** (registered in `catalog/locations.yaml`, organized by arm: `offline-grpo/`, `online-grpo/`, with historical Gold & `k = 2` seals left untouched in `spar-sampling-sft-artifacts`). *(Fallback if preferring zero new HF repo creation: export under `Prasadmahadik/spar-sampling-sft-artifacts` :: `c-attribution/sparse-rewiring/offline-grpo/`.)*
