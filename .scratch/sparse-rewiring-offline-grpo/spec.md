# Sparse Rewiring on Offline GRPO: Specification

**Status:** `ready-for-agent` — design decisions (`OG-D1`–`OG-D5`, `OG-D9`) confirmed by the user on 2026-12-05; synced to `research-hub/tracks/gsm8k-spar/02-offline-grpo-sparse-rewiring/SPEC.md`. No paid GPU spend, RunPod launch, or HF upload is authorized by this specification alone.
**Date:** 2026-12-05
**Design reference:** `.scratch/sparse-rewiring-offline-grpo/design.md`

---

## Problem Statement

Dense Offline GRPO (`offline-grpo-v1`) lifts `Qwen/Qwen2.5-1.5B-Instruct` on `gsm8k-test-cohort150` from `68.0%` (`102/150`) to `72.7%` (`109/150`) while preserving base response length (`~225` vs. `216.5` tokens), avoiding both Gold SFT's length/accuracy collapse (`128–138` tok, `52.7%–66.0%`) and Sampling SFT `k = 2`'s length inflation (`270–283` tok). However, first-order C-attribution failed to localize causal GRPO neurons (`0.0 pp` ablation change, split-half $\rho = 0.003$), whereas Hard-Concrete sparse neuron rewiring localized **11–20 MLP neurons** recovering `>91%` of dense LoRA CE gain on both Gold SFT and Sampling SFT `k = 2`.

We need a mathematically sound, provenance-sealed **Sparse Offline GRPO** rewiring pipeline over the existing verified 512 × 8 Offline GRPO pool (`offline-grpo.training-pool`) that:
1. Prevents multi-epoch negative-advantage divergence and PPO clip-induced gate collapse under Hard-Concrete $L_0$ regularization;
2. Calibrates $\lambda$ from measured held-out RL surrogate headroom before training;
3. Phase-gates Rank-1 `seed 42` before spending compute on replication (`seed 43`) — with Rank 0 omitted per `OG-D4`; and
4. Exposes a clean `GRPOWindowSource` seam so future **Sparse Online GRPO** plugs into the same core trainer without rewriting the pipeline.

---

## Solution

Add a new, isolated sparse-Offline-GRPO layer in `pilot_eval/` without mutating any sealed Gold (`launch-record-v1`), `k = 2` (`sparse-rewiring-k2/launch-record-v1`), or dense Offline GRPO (`offline-grpo-training-v1`) contracts:

1. **Stage 0 (CPU Implementation & Tests):**
   - Add `pilot_eval/sparse_rewiring_offgrpo_plan.py` (`sparse-rewiring-offgrpo/launch-record-v1`, strict YAML float/type checking, full executable-tree SHA-256 binding, 1,024-step window schedule over the sealed 512 × 8 pool, two-sided `[4, 40]` gate routing).
   - Add `pilot_eval/rewire_grpo_training.py` implementing the **One-Sided TIS-CISPO** Hard-Concrete training loop, `GRPOWindowSource` protocol (`OfflinePoolWindowSource` now; Online seam ready), frozen base `log_mu` precomputation via `rm.off(model)`, fixed-constant denominator $D_{\text{const}}$, exact zero-advantage draw skipping, 4-prompt `SharedMaskCache` grouping (2 draws/step), and 3-Act schedule (20-step warmup, cosine to `0`, binary freeze `z_det > 0` after step `960`).
   - Add `pilot_eval/rewire_offgrpo_launch.py` and `scripts/generate_val128_grpo_pool.py` integrating with `RewireBackend`, `c_attribution_chain.Chain`, `rewire_checkpoint.CheckpointSink`, `rewire_qualification`, and `rewire_evaluation`.
2. **Stage 1 (GPU — `val128` Untuned GRPO Pool & Reference Bar):**
   - Generate and seal `val128-grpo-pool.json` (`128` `gsm8k-train-val128` questions × `8` untuned draws = `1,024` draws using exact Pilot-4 / Offline-GRPO decoding: `T=1.0, top_p=1.0, top_k=0, cap=1024, hf-fp32-ieee`, `flexible-v3`).
   - Evaluate `untuned` (step 0) and `dense-offline-grpo` (`checkpoint-64`, `sha256: 66015518...`) on `val128-grpo-pool` TIS surrogate $\mathcal{J}_{\text{TIS}}$, `val128` greedy accuracy/length, and `cohort150` greedy accuracy/length.
   - Seal `references/offline_grpo_headroom.json` recording $\Delta\mathcal{J}_{\text{off-GRPO}}$ and derived $\lambda_{\text{scaled}} = 6.0 \times 10^{-4} \cdot (\Delta\mathcal{J}_{\text{off-GRPO}} / 0.1777)$.
3. **Stage 2 (GPU — Scout Run A: Rank 1, `seed 42`):**
   - Train `sparse-offgrpo-r1-scaled-s42` at $\lambda_{\text{scaled}}$ for `1,024` steps (freeze after `960`).
   - Evaluate two-sided survival gate (`[4, 40]` binary survivors at step `1,024`): if `< 4`, authorize Conditional Run B1 at $\lambda_{\text{scaled}} / 3.0$; if `> 40`, authorize Conditional Run B2 at $\lambda_{\text{scaled}} \times 3.0$.
4. **Stage 3 (GPU — Replication on Validated $\lambda^*$):**
   - Run **Rank 1 `seed 43`** (`sparse-offgrpo-r1-*-s43`) at the validated $\lambda^*$ (bound by verified Stage-2 gate receipt). *(Rank 0 is out of scope per `OG-D4`.)*
5. **Stage 4 (Separate Post-Hoc Multi-Lens & Cross-Arm Analysis):**
   - Export survivor JSONs and `val128` activation shifts ($\Delta a_j$) via `scripts/extract_survivor_shifts.py`.
   - Run parameterized 4-lens `down_proj` decoding (`Logit`, `J-Lens`, `J++`, `R-Lens`), 18-token GSM8K/style/EOS probes, 3-way neuron & subspace comparison (`Gold SFT` vs. `Sampling SFT k=2` vs. `Offline GRPO`), and `c-production-1` `global64` overlap.

---

## User Stories

1. As a researcher, I want all sealed Gold (`v1`), `k = 2`, and dense Offline GRPO schemas and artifacts left untouched, so historical provenance is never invalidated.
2. As a researcher, I want Sparse Offline GRPO to consume the exact verified 512 × 8 pool (`offline-grpo-pool-handoff-v1`, `windows.json`) without retokenizing or re-scoring divergently, so comparisons with Dense Offline GRPO hold training data fixed.
3. As a researcher, I want multi-epoch Offline GRPO training bounded on negative advantages while keeping gradients alive past the upper ratio cap on positive advantages, so 16-epoch Hard-Concrete training neither blows up logits nor collapses active gates via clip silence.
4. As a researcher, I want $\lambda$ derived prior to training from a sealed `val128` GRPO reference bar (`Untuned` vs. `Dense Offline GRPO ckpt-64`) using the same headroom ratio logic that worked for `k = 2`, rather than ad-hoc sweeps.
5. As a researcher, I want Rank-1 `seed 42` gated on `[4, 40]` final binary survivors before launching `seed 43`, so compute is spent on replication only after $\lambda^*$ is validated.
6. As a researcher, I want the training loop cleanly separated from the rollout data source via `GRPOWindowSource`, so Sparse Online GRPO can later plug in live `Same-u` rollout generation with minimal new code.
7. As a researcher, I want every run to follow `spar-pilot`'s IEEE FP32 determinism, `sl-0`/HF durability, pre-stop record ordering, and `catalog/` registration contracts.
8. As a researcher, I want final checkpoints directly compatible with our existing `down_proj` 4-lens decoder and $\Delta a_j$ extractor so Offline GRPO integrates straight into the unified monograph.

---

## Implementation Decisions

### 1. Plan & Launch Record Schema (`pilot_eval/sparse_rewiring_offgrpo_plan.py`)
- New schema: `sparse-rewiring-offgrpo/launch-record-v1` and `sparse-rewiring-offgrpo/plan-v1` (strictly separate from Gold and `k = 2`).
- Bind full executable tree (`pilot_eval/` and `scripts/`, refusing dirty trees on `seal`/`precheck`/`run`), exact pool handoff hash (`windows.json` + `handoff.json`), pinned Dense Offline GRPO checkpoint-64 weights (`sha256: 6601551812ab754ccf35c0fbd5f6cf181786636683e9367b24c4f92451a1c93f`), and sealed `val128-grpo-pool.json`.
- Enforce typed YAML numbers (`cc.NUM`, `cc.INT`, `cc.TEXT` — rejecting stringified scientific notation like `'6e-4'` and booleans).
- Window schedule (`1,024` steps = `16` epochs × `64` windows):
  - Epoch 1 (steps `1..64`): exact `offline-grpo-v1` 64-window order (`8` distinct questions × `8` draws).
  - Epochs 2..16 (steps `65..1024`): reshuffle the 512 question IDs per epoch with `random.Random(data_order_base + epoch - 1)` and partition into 64 eight-question windows (`64` draws/window).
- Routing & gate enforcement:
  - Stage-2 Run A (`r1-scaled-s42`) requires sealed Stage-1 `offline_grpo_headroom.json` with $\Delta\mathcal{J}_{\text{off-GRPO}} > 0$.
  - Stage-2 Conditional Run B1 (`lambda / 3.0`) requires verified Run A `s42` with `< 4` binary survivors; Run B2 (`lambda * 3.0`) requires verified Run A `s42` with `> 40` binary survivors.
  - Stage-3 (`r1-*-s43`) requires a verified gate receipt from an `r1` `s42` run whose final binary survivor count lies in `[4, 40]` under matching inputs and executable digest.

### 2. Core GRPO Rewiring Trainer (`pilot_eval/rewire_grpo_training.py`)
- **Model & runtime:** `RewireMLP` (`pilot_eval/rewire_module.py`) installed on `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, `250,880` MLP neurons, `gate_proj` + `up_proj` reads, frozen `down_proj`), FP32 IEEE (`set_ieee_precision()`), eager attention, `use_cache=False`, non-reentrant gradient checkpointing, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Precomputed frozen `log_mu`:** Before step 1 (after verifying Step-0 zero-change and frozen base SHA-256), compute and cache teacher-forced token log-probabilities $\ln \mu(o_{i,t})$ for all `4,096` pool draws under `with rm.off(model), torch.inference_mode():` (verify all finite; check exact agreement against a sample of `offline_grpo_diagnostics.score_window`).
- **One-Sided TIS-CISPO Objective (`OG-D1`):**
  - Advantages: `grpo_algorithm.group_advantages(effective_rewards)` with `effective_reward = 0.0 if capped else float(reward_v3)` (`ddof=1, eps=1e-4`), identical to Dense Offline GRPO.
  - Importance weight: $\rho_{i,t} = \exp(\ln \pi_{\theta, z}(o_{i,t}) - \ln \mu(o_{i,t}))$ (clamped in log-space before `exp` at `[-30.0, +30.0]` for numerical finiteness), $w_{i,t} = \mathrm{detach}(\min(\rho_{i,t}, C))$ with $C = 2.0$.
  - Denominator: fixed constant $D_{\text{const}} = \bar{T}_{\text{pool}}$ (pool-wide mean tokens per 8-prompt window, computed once from `windows.json`).
  - Zero-advantage draw skip: draws with `advantage == 0.0` (dead groups) are skipped during forward/backward while keeping $D_{\text{const}}$ unchanged (verified bit-for-bit identical on CPU fixture).
  - Optional KL term: if `beta_kl > 0.0`, add Schulman $k_3$ estimator $\frac{\beta_{\text{KL}}}{D_{\text{const}}} \sum (\rho^{-1} - \ln \rho^{-1} - 1)$ across active draws (default `beta_kl = 0.0`).
  - $L_0$ term: applied once per step when not frozen: $\lambda_{\text{step}} \sum_{\ell, j} \mathbb{P}(z_{\ell, j} > 0)$ with $\lambda_{\text{step}} = \lambda \cdot \mathbf{1}[f_{\text{active}} > 0]$.
- **Mask noise grouping (`SharedMaskCache`):**
  - `prompts_per_mask = 4` (2 mask draws per 8-prompt window: prompts `0..3` share `u_0`, prompts `4..7` share `u_1`).
  - Within each 4-prompt mask group, accumulate gradients across `microbatch_draws` (`4` or `8` padded draws, right-padded with explicit attention mask; loss masked strictly to completion tokens).
- **Optimizer & 3-Act schedule:**
  - `AdamW(foreach=False)`, `betas = (0.9, 0.99)`, `eps = 1.0e-8`, `weight_decay = 0.0`.
  - Read group: Rank-1 `read_lr = 1.5e-3` (`OG-D5` `[user 2026-12-05]`), gradient norm clipped at `1.0`.
  - Mask group: `mask_lr = 0.1`, unclipped, `log_alpha_init = 1.0`, `beta = 2/3, gamma = -0.1, zeta = 1.1`.
  - Schedule: `1,024` steps, linear warmup `20`, cosine to `0` at `1,024`; freeze `z_det > 0` after step `960` (`hc.freeze_log_alpha`, `cache.freeze()`, `rm.set_gate(model, None)`), polishing frozen binary survivors for steps `961..1024`.
- **Diagnostics logged every step (`logs/steps.jsonl`):**
  - `pg_loss`, `tis_surrogate` (true bounded $\mathcal{J}_{\text{TIS}}$ scalar), `kl_k3` (logged even when `beta_kl == 0`), `l0_loss`, `total_loss`, `mean_rho`, `p95_rho`, `upper_clip_frac` ($\rho > C$), `low_rho_frac` ($\rho < 0.1$), `dead_group_fraction`, `active_draws`, `expected_active`, `nonzero_z_det`, `grad_norm_reads`, `grad_norm_masks`, `lr_reads`, `lr_masks`, `mask_group_log`.
- **Checkpoints & Validation Cadence:**
  - Checkpoints: all 11 checkpoints `[0, 8, 16, 32, 64, 128, 256, 512, 768, 960, 1024]` (~37 MB/seed total; weights + `log_alpha` + seal only; no optimizer state; crash restarts from step 0 deterministically), plus all 65 FP16 `masks/trace/*.npz` snapshots (~25–32 MB/seed), logs, and greedy JSONL responses (~70 MB/seed total exported to dedicated private HF repo `Prasadmahadik/spar-sparse-rewiring-artifacts` under `offline-grpo/`, registered in `catalog/locations.yaml`).
  - Every `16` steps: held-out `val128-grpo-pool` TIS surrogate $\mathcal{J}_{\text{TIS}}$ + `val_kl_k3` with deterministic masks (`logs/validation.jsonl`) and FP16 `log_alpha` snapshot (`masks/trace/<step>.npz`).
  - Every `64` steps from `256`: settle diagnostics (`SettleTracker`, `logs/settle.jsonl`).
  - All 11 checkpoints: greedy `val128` (`flexible-v3`, `cap=1024`, `eos_token_id=151645`).
  - Step `1,024` only: exploratory greedy `cohort150` (D12).

### 3. `GRPOWindowSource` Seam for Future Online GRPO
- `train_rewire_grpo(...)` accepts any `window_source: GRPOWindowSource` returning a typed `GRPOWindowBatch(step, prompt_ids, prompt_token_ids, completion_token_ids, advantages, ref_log_probs, dead_group_fraction, mask_groups, pre_drawn_u=None)`.
- When `pre_drawn_u` is `None` (Offline), the trainer calls `cache.draw_group()` per half-window. When `pre_drawn_u` is supplied (future Online GRPO, where `OnlineRolloutWindowSource` drew `u` before `model.generate()`), the trainer installs it via `cache.set_group_u(u_by_layer)` so rollout and update share the exact same `u` (resolving Clash #1 without touching the trainer core).

### 4. Qualification & Pod Safety (`pilot_eval/rewire_qualification.py` extension)
Before any production training arm runs on A100-80GB, automatic qualification must pass:
1. `memory_fraction <= 0.80` over 4 disposable Offline GRPO steps for Rank 1 on A100-80GB.
2. **Batched-vs-singleton gradient parity:** padded `microbatch_draws` (`4` or `8`) agrees with `microbatch_draws = 1` on both read and `log_alpha` gradients within `rtol=1e-5, atol=1e-6` under fixed `u`.
3. **Gradient-checkpointing parity:** non-reentrant checkpointing matches unchecked backward within `1e-5` under fixed `u`.
4. **Step-1 push oracle:** at step 1 ($\pi = \mu$), TIS-CISPO gradients on reads match an independent single-sequence unweighted policy-gradient calculation (`independent_push` with $D_{\text{const}}$) within `atol=1e-6, rtol=1e-4`.
5. **Runtime & volume checks:** `HF_HOME` on container disk, `HF_HUB_ENABLE_HF_TRANSFER=0`, `set_ieee_precision()` readback, `RUNPOD_POD_ID` match, persistent `sl-0` mount verification, and `shutil.copyfile`-only volume mirroring.

---

## Testing Decisions

All Phase-0 tests run strictly on **CPU with a tiny mock Qwen2 model** (no CUDA, no network, no model download; skipped imports are failures):

1. **Backward compatibility:** Existing Gold (`sparse_rewiring_plan`), `k = 2` (`sparse_rewiring_k2_plan`), and dense `offline_grpo` test suites pass unmodified.
2. **Plan & routing validation (`test_sparse_rewiring_offgrpo_plan.py`):**
   - Accepts valid `sparse-rewiring-offgrpo/launch-record-v1`, rejects stringified floats (`'6e-4'`), booleans, dirty executable trees, and mismatched pool/adapter hashes.
   - Verifies deterministic 1,024-step epoch reshuffling (epoch 1 equals frozen dense window order; epochs 2..16 cover all 512 unique questions per epoch).
   - Verifies two-sided gate routing: `< 4` authorizes Run B1 (`lambda / 3`), `> 40` authorizes Run B2 (`lambda * 3`), `[4, 40]` authorizes Stage-3 (`r1 s43`) and refuses Run B.
3. **TIS-CISPO math & numerical safety (`test_rewire_grpo_training.py`):**
   - **Step-1 parity test:** At step 0/1 ($\rho = 1$), TIS-CISPO gradients match independent FP64 per-sequence hand calculation (`atol=1e-6, rtol=1e-6`).
   - **No Clipped Silence on winners:** When $\hat{A} > 0$ and $\rho = 5.0 > C = 2.0$, gradient w.r.t. `rewire_log_alpha` is non-zero and equals `C * A * grad(log_p)`.
   - **Bounded negative advantages:** When $\hat{A} < 0$ and $\pi$ shrinks toward `1e-5`, gradient norm shrinks linearly with $\pi$ (bounded; no blow-up over 20 repeated steps on the same synthetic negative batch, whereas unweighted DAPO diverges).
   - **Zero-advantage draw skipping:** Skipping dead-group draws produces bit-for-bit identical gradients (within FP32 round-off `1e-7`) to computing all 64 draws with `advantage == 0`.
   - **Shared mask & `pre_drawn_u` seam:** Two 4-prompt mask groups match padded batch vs. singleton (`1e-6`), gradient-checkpointed vs. unchecked backward (`1e-6`), and `pre_drawn_u` injection via `cache.set_group_u()` reproduces exact Online-style `Same-u` replay.
   - **3-Act hardening & base integrity:** Freezing after `freeze_step` produces strictly binary `z_det in {0, 1}`, zeros `log_alpha` gradients, keeps `frozen_weight_hash` unchanged before/during/after training, and passes deterministic restart-from-step-0 identity test.
4. **End-to-end real-path CPU chain test (`test_rewire_offgrpo_launch.py`):**
   - Runs `seal -> precheck -> Chain (preflight -> qualification -> references -> train -> eval)` with a tiny `save_pretrained` Qwen2 model, tiny PEFT dense-offline-grpo reference adapter, real sealed synthetic pool, and stubbed CUDA/mount/Hub/stop — verifying `arm_evidence` seal, clean-directory restore, and `sl-0` `utime`-refused copy behavior.

---

## Out of Scope

- Rank-0 (full-row) Offline GRPO sparse rewiring (dropped per `OG-D4` `[user 2026-12-05]`).
- Implementing or launching live-rollout **Sparse Online GRPO** (only the clean `GRPOWindowSource` / `pre_drawn_u` seam is included here; Online rollout generation is a separate follow-up spec).
- KL-distillation from Dense Online/Offline GRPO checkpoints (optional separate follow-up).
- Rerunning Gold SFT, Sampling SFT `k = 2`, or dense Offline GRPO, or modifying any sealed `v1` / `k2` schemas.
- Full grid sweeps over $\lambda$, $C$, or $\beta_{\text{KL}}$ beyond the pre-registered Stage-1 headroom scaling and conditional Run B1/B2 gate.
- Causal single-revert / transplant ablations (deferred to follow-up on saved final checkpoints, same as D23).
- Any paid cloud launch, RunPod volume modification, or HF push by virtue of this spec alone.
