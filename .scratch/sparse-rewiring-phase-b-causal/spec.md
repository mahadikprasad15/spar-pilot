# Phase B Run 1: Causal & Mechanistic Evaluation Suite — Specification

**Status:** `ready-for-review` — implementation (`scripts/run_phase_b_causal_suite.py`) and CPU unit tests (`tests/test_phase_b_causal_suite.py`, 7/7 passing) complete; ready for independent spec/code review prior to A100 execution. No paid GPU spend, RunPod launch, or HF upload is authorized by this specification alone.
**Date:** 2026-12-07
**Design reference:** `.scratch/sparse-rewiring-phase-b-causal/design.md`

---

## Problem Statement

Completed Links 1 & 2 of the SPAR GSM8K Sparse Rewiring study (`Qwen/Qwen2.5-1.5B-Instruct`, 28 layers × 8,960 MLP neurons = 250,880 neurons) established three correlational results:
1. **Extreme SFT sparsity:** `11–12` neurons recover `91.1%–95.7%` of Dense Gold CE (`val128`: `66.4%–68.8%`; `cohort150`: `52.7%–66.0%`), and `19–20` neurons recover `91.7%–91.9%` of Dense Sampling-SFT `k = 2` CE while matching or beating Dense `k = 2` accuracy (`val128`: `84.4%–85.9%`; `cohort150`: `70.7%–74.7%`).
2. **Real-neuron-validated output-subspace reproducibility (Phase A1):** Despite low exact neuron-ID overlap (`2/21` Gold, `5/34` `k = 2`, `0/63` Gold vs `k = 2`), disjoint `R-Lens` and `J-Lens` subspaces beat 200 layer-matched real-neuron draws (`p = 0.0050`), and Gold devotes `46%–50%` of its neurons (`≥ 5σ`, mean `6.16–6.29σ`) to 18 surface-formatting probes versus `14%` (`3.33σ`) in `k = 2`.
3. **Sparse-to-Dense `k = 2` weight alignment (Phase A2):** Sparse `k = 2` hits Dense `k = 2` LoRA Ranks `#1, #2, #8, #11, #19, #25`, and the remaining 44 disjoint Dense Top-50 neurons align with Sparse `k = 2` at `p = 0.0050` (including raw `down_proj` with no lens: `cos(θ₁) = 0.802` vs `0.373`), with Dense Top-50 matching Sparse `k = 2`'s low formatting-probe intensity (`3.04σ`, `4% ≥ 5σ`).

**What remains unproven (Links 3 & 4 + Link 5 calibration):**
1. **No per-token activation shifts `Δa_j(t)` or firing contexts** exist for Gold s42 or `k = 2` s42/s43 (and Gold s43 only has token-averaged stats, hiding bidirectional switches like `L19 #5606` and `L27 #3855`).
2. **No causal ablations** have been run in Sparse Gold or Sparse `k = 2` — we cannot yet tell whether `k = 2`'s `+4–5.5 pp` gain is purely CoT-length/LaTeX-mediated or driven by non-formatting (`"Given"`, verification, L27) neurons.
3. **No causal bridge to Dense LoRA** exists — we have not yet checked Dense Gold read-energy ranks nor tested whether base-clamping the sparse indices + `R-Lens`-aligned Dense cluster hurts Dense LoRA more than an equal-energy, same-layer unaligned control.
4. **No effective write rank (`Δh_final` PCA) comparison** exists across the 4 Dense arms (Dense Gold, Dense `k = 2`, Dense Offline-GRPO, Dense Online-GRPO), and **no pre-collapse peek** has been run on our already-saved Offline-GRPO sparse checkpoints (`step 32..512`) to calibrate Phase C's `beta_kl` fix.

---

## Solution

Provide a single, self-contained, resumable evaluation suite (`scripts/run_phase_b_causal_suite.py`) that loads `Qwen/Qwen2.5-1.5B-Instruct` **once** in IEEE FP32 and executes five independently checkpointed stages (`b1`–`b5`) on `sl-0` artifacts within ~45–50 minutes on 1× A100-80GB:

1. **Preflight & Shared Base Stream (`shared_base_val128_stream.json`):**
   - `--check-paths` verifies all 13 configured `sl-0` paths in `< 1s` without loading model weights.
   - Measures untuned base `val128` Gold CE (`~0.5728`), `val128-k2` CE (`~0.3117`), and generates + caches the untuned base model's `val128` greedy responses (`shared_base_val128_stream`) so Stages B1 and B4 compare all arms on an identical, unconfounded token stream.
2. **Stage B1 (`b1_activation_shifts.json`) — Per-Token `Δa_j(t)`, 4-Category Firing Profile & Temporal Twin Correlations:**
   - Evaluates all 4 completed sparse Rank-1 arms (`gold_r1_s42`, `gold_r1_s43`, `k2_r1_s42`, `k2_r1_s43`) via paired base (`rm.off`) vs. rewired (`z_det`) forward passes on:
     1. `shared_base_val128_stream` (unconfounded Gold-vs-`k = 2` discrimination), and
     2. each arm's own sealed validation target (`val128` Gold or `val128-k2`).
   - Outputs per survivor: all-token & answer-only `mean_delta`, `mean_abs_delta`, `frac_pos`, `frac_neg`, `active_pole`, effective writes (`Δa · ||v||`), **4-category breakdown** (`prompt`, `formatting_delim`, `numeric_op`, `reasoning_prose`), and top-5 `+` / `−` answer firing contexts (12-token prefix + `▶` + 3-token suffix).
   - Computes exact token-by-token Pearson correlation matrices `corr_t(Δa_A(t), Δa_B(t))` on `shared_base_val128_stream` for `gold_r1_s43 × gold_r1_s42`, `k2_r1_s42 × k2_r1_s43`, `gold_r1_s43 × k2_r1_s42`, and `gold_r1_s43 × k2_r1_s43`.
3. **Stage B2 (`b2_sparse_ablations.json`) — Sparse Causal Ablations (`z_j → 0`):**
   - Reverts target survivor subset $S$ cleanly to base (`z_{l,j} = 0`) without altering base weights or other survivors' gates.
   - **Tier 1 (CE LOO):** Evaluates `val128` CE (`own_target`) for intact baseline + every individual survivor across all 4 arms (`11 + 12 + 19 + 20 = 62` fast forwards).
   - **Tier 2 (Batched Greedy `val128`):** Evaluates intact baseline, curated priority LOO + top-3 CE drivers per arm, and curated functional groups:
     - Gold s43: `format_stopping_suppressors` vs. `late_gsm8k_syntax_writers`.
     - Gold s42: `format_eos_suppressors` vs. `late_arithmetic_cues`.
     - `k = 2` s42/s43: `format_length_switches` vs. `shared_l27_hub` vs. `non_format_candidates`.
   - Records `accuracy` (`flexible-v3` reward, `0` if capped), `tokens_mean/median`, `capped`, style counts (`latex`, `bold`, `calc_tag`, `hash4`, `given`, `repetition_loop`), and per-item correctness for post-hoc McNemar testing.
4. **Stage B3 (`b3_dense_knockouts.json`) — Dense Gold Ranks & Energy-Matched Dense LoRA Base-Clamping Knockouts:**
   - Computes exact Dense LoRA read-energy ranks (`||ΔW_gate[j]||² + ||ΔW_up[j]||²`) for both `dense_k2` and `dense_gold` (`checkpoint-64`) and records where every sparse survivor ranks.
   - Constructs disjoint sets: `exact_sparse` (union of sparse survivors per regime), `exact_sparse_control` (equal count, same layer, closest Dense read energy), `aligned_25` (top-25 non-sparse Dense Top-200 neurons by `R-Lens` projection onto the sparse subspace), and `control_25` (25 non-sparse Dense Top-200 neurons matched for layer & read energy with minimal sparse-subspace cosine).
   - Evaluates 5 conditions per Dense arm (`intact`, `knockout_exact_sparse`, `knockout_exact_sparse_control`, `knockout_sparse_plus_aligned25`, `knockout_sparse_plus_control25`) on `val128` CE + greedy `val128` accuracy/length/style via a pure-PyTorch `dense_lora_overlay` hook that zeros `lora_B[j, :]` on `gate_proj` and `up_proj` without mutating base weights or requiring `peft`.
5. **Stage B4 (`b4_dense_effective_rank.json`) — Final-Layer Effective Write Rank (`Δh_final` PCA):**
   - Runs 1 teacher-forced pass on `shared_base_val128_stream` for all 4 Dense `checkpoint-64` adapters (`dense_gold`, `dense_k2`, `dense_offgrpo`, `dense_ongrpo`), recording answer-token $\Delta h_{\text{final}}(t) = h_{\text{dense}}(t) - h_{\text{base}}(t)$ right after layer 27.
   - Computes exact `1536 × 1536` covariance eigenvalues → Participation Ratio (`PR`), `d90`, `d95`, `rms_delta_h_norm`, top-10 variance fractions, and `sparse_r2_explained` (for Gold and `k = 2` against their `R-Lens`-transported sparse bases).
6. **Stage B5 (`b5_offgrpo_peek.json`) — Pre-Collapse Offline-GRPO Checkpoint Peek:**
   - Loads already-saved Offline-GRPO checkpoints (`step 32, 64, 128, 256, 512`) from `sl-0` and evaluates `nonzero_z_det`, greedy `val128` accuracy, `tokens_mean`, `capped`, and `repetition_loop` count to calibrate Phase C's `beta_kl` and step budget.

---

## Functional & Scientific Contracts (Reviewer Checklist)

1. **Zero Historical Mutation:** Must not modify any existing sealed checkpoint, plan, `pilot_eval/` module, or canonical HTML report.
2. **Exact Evaluation Parity:**
   - Runtime precision: IEEE FP32 (`allow_tf32 = False`, `attn_implementation="eager"`).
   - Validation CE: exact token-weighted completion loss via `pilot_eval.sft_backend.completion_loss` (`num_items_in_batch = total_supervised_tokens`).
   - Greedy decoding & scoring: `pilot_eval.c_attribution_generation.greedy` (`do_sample=False`, left-padded, `eos_token_id=151645`, `cap=1024`) and `cg.score` (`reward = 0 if capped else int(flexible_v3['correct'])`).
3. **Exact Base Reversion & Non-Mutation Invariants:**
   - Sparse ablation (`ablate_sparse_neurons`): ablating all active survivors must match `with rm.off(model):` logits and CE to `< 1e-6`; exiting context must restore exact prior gates.
   - Dense LoRA overlay (`dense_lora_overlay`):
     - Must match explicit merged weights `W + (lora_alpha / r) * B @ A` to `< 1e-5`.
     - Must safely coexist with already-installed `RewireMLP` modules (forcing `rm.off(model)` inside the context and restoring prior `enabled` state on exit).
     - Must never mutate base model weights.
     - On an MLP-read-only LoRA (`gate_proj`, `up_proj`), knocking out all `intermediate_size` neurons must recover exact untuned base logits to `< 1e-6` in **both** `forward(use_cache=False)` and autoregressive `generate(use_cache=True)`.
4. **Matched-Control Disjointness (Stage B3):**
   - `exact_sparse`, `exact_sparse_control`, `aligned_25`, and `control_25` must be mutually disjoint (within each pair and between exact-sparse and aligned/control-25), and `aligned_mean_sub_cos > control_mean_sub_cos`.
5. **Exact Effective-Rank Math (Stage B4):**
   - On a rank-1 final-layer write perturbation along unit vector $b$, `participation_ratio == 1.0`, `d90 == 1`, and `sparse_r2_explained(basis=b) == 1.0`.
6. **Resumability & Atomic Durability:**
   - Every stage writes atomically (`*.tmp` → `os.replace`) to its own JSON file; Stage B2 & B3 also checkpoint incrementally after each arm. Re-running without `--force` skips already-completed stage JSONs cleanly.
7. **Evaluation-Only Guard (D12):**
   - All Phase B ablations and diagnostics run strictly on `gsm8k-train-val128` (zero `cohort150` tuning or prior-use contamination).

---

## Out of Scope

- Training or modifying any sparse or dense checkpoint (Phase C handles the `beta_kl > 0` Offline-GRPO rerun).
- Full 28-layer × 10-checkpoint PCA pipelines or intermediate mask-selection trajectories (explicitly cut from the 5-link critical path).
- Modifying `gold-down-proj-report.html`, `k2-vs-gold-report.html`, or `monograph.html` (deferred to Phase D consolidation).
