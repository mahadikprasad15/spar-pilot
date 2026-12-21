# Phase D Technical Specification — Objective Decomposition, Clean-Gold Counterfactual, and Trained Random-K Controls

**Date:** 2026-12-20  
**Companion Design Doc:** [DESIGN.md](./DESIGN.md)  
**Target Scripts (`spar-pilot`):**
1. `scripts/run_phase_d_ce_decomp.py` (Stage 1)
2. `scripts/run_phase_d_clean_gold.py` (Stage 2)
3. `scripts/run_phase_d_random_k.py` (Stage 3)
4. `pilot_eval/phase_d_common.py` (shared token taxonomy, deterministic Clean-Gold cleaner, `True-Math` + `flexible-v3` dual scorer, sealed `RewireMLP` frozen-mask/reset helpers, `FP32+TF32` / `strict_fp32` flags, subspace alignment to $L_0$, exact Mann-Whitney U, bootstrap CI math)
5. `tests/test_phase_d_contracts.py` (CPU-only unit tests verifying every invariant before Pod launch)

**Output Root (RunPod Volume):** `/workspace/neuron-audit/c-attribution/phase-d/`  
**HF Backup Repo:** `Prasadmahadik/spar-sparse-rewiring-artifacts` (prefix `phase-d/`)

---

## 1. Shared Contracts (`pilot_eval/phase_d_common.py`)

### 1.1 Dual Scorer Contract (`score_dual`)
Every greedy generation evaluation in Phase D MUST score every completion with **both** graders and emit per-item + aggregate metrics:
- **`flexible-v3`:** Imported directly from `spar-pilot`'s existing official `scoring.py` (exact backward compatibility with Phases A–C).
- **`true_math`:** Gold-blind final-number extractor ported verbatim from `audit_scoring_all_models.py` (handles `####`, `\boxed{}`, Markdown bold `**75**`, and final-paragraph numbers; asserted invariant: `v3_ok_tm_miss == 0` across every arm!).
- **Required aggregate keys (never omitted, never `0.0` placeholder):**
  ```json
  {
    "n": 150,
    "v3_correct": 108, "v3_acc": 0.7200,
    "true_math_correct": 109, "true_math_acc": 0.7267,
    "v3_ok_tm_miss": 0,
    "capped": 1,
    "tokens_mean": 205.7, "tokens_median": 198.0,
    "calc_tag_rate": 0.0, "hash4_rate": 0.42, "latex_rate": 0.18
  }
  ```
- **Hard assertion:** `assert agg['tokens_mean'] > 10.0` and `assert agg['v3_ok_tm_miss'] == 0` (prevents Phase C `r1`'s silent `len=0.0` key bug!).

### 1.2 Token-Category Taxonomy (`classify_response_tokens`)
Given a response token ID sequence `y = [y_1, ..., y_T]` and decoded token strings `s_t = tok.decode([y_t], skip_special_tokens=False)`:

- **View A (`coarse`, exact 3-bucket Phase-B1 parity):**
  1. `formatting_delim`: `y_t` is special/EOS (`<|im_end|>`, `<|endoftext|>`) OR any char in `s_t` is in `("\n", "\r", "\\", "*", "#", "[", "]", "{", "}", ":", "<", ">")` OR `"boxed" in s_t` OR `s_t.strip() in ("", "---", "___")`.
  2. `numeric_op`: non-empty `s_t.strip()` and all chars in `"0123456789.,+-*/=×÷$%()"`.
  3. `reasoning_prose`: everything else.

- **View B (`fine`, 6 disjoint buckets + 2 sub-tags):**
  Evaluated in strict priority order so every token lands in **exactly one** bucket:
  1. `newlines_eos`: `y_t in {eos_id, im_end_id}` OR `s_t.strip() == ""` and `("\n" in s_t or "\r" in s_t)`.
  2. `syntax_markup`: any char in `s_t` is in `("\\", "*", "#", "[", "]", "{", "}", "<", ">", ":")` OR `"boxed" in s_t` OR `s_t.strip() in ("---", "___")`.
  3. `digits_only`: `s_t.strip()` non-empty and contains at least one ASCII digit `0-9` and all chars in `"0123456789.,"` (not pure `.` or `,`).
     - **Sub-tag `digit_role`:** `'post_equals_digit'` if the immediately preceding non-whitespace token(s) within 3 tokens contain `'='` without an intervening `'\n'` or `'>>'`; `'post_calc_copy_digit'` if immediately following `'>>'`; else `'other_digit'`.
  4. `math_ops`: `s_t.strip()` non-empty and all chars in `"+-*/=×÷$%().,"` (not matched by `digits_only`).
  5. `discourse_transitions`: token index $t$ is within the **first 2 non-whitespace tokens** of the response OR after a `\n` / sentence-ending `.` AND `s_t.strip().lower()` is in `{"step", "first", "second", "third", "next", "then", "now", "so", "therefore", "thus", "hence", "finally", "total", "additionally", "furthermore", "however", "to", "let", "let's", "since", "because", "answer", "final"}`.
  6. `reasoning_prose_body`: all remaining tokens.

- **Occurrence tag (`occurrence_index`):** For tokens containing `'<<'` or `'\\'`, tag `occ_idx = 1` (first occurrence in that response) vs. `occ_idx >= 2` (repeat occurrence) to test *Initiation vs. Maintenance* in CE space.

### 1.3 Problem-Level Paired Bootstrap (`paired_bootstrap_ci`)
- Resample **problem indices** `idx ~ Uniform({0, ..., N_prob - 1})` with replacement (`B = 10,000`, fixed `seed = 42`, `numpy.random.default_rng`).
- On each resample, recompute total/category $\Delta\text{CE}_c$, $w_c^D$, $\bar{g}_c$, and $R_c$ from per-problem token sums (exact ratio-of-sums on each bootstrap replicate).
- Report `[p2.5, p97.5]` 95% percentile CI. Suppress $R_c$ (`null`, with `"ratio_suppressed_reason": "dense_gain_below_0.005"`) whenever $\Delta\text{CE}_c^D < 0.005$ nats.

### 1.4 Precision & Runtime Contract (Option 1B — Zero BF16 Casting)
- **Pinned Pod environment:** `torch==2.9.0+cu128`, `transformers<5`, `peft`, `safetensors`, `pyyaml`, `huggingface_hub`. Every output JSON records `env: {torch, transformers, gpu_name, precision_mode}`.
- **Two explicit execution modes (backbone ALWAYS loads and stays in `torch.float32`, using sealed `pilot_eval.rewire_module.RewireMLP`):**
  - `strict_fp32`: `dtype=torch.float32`, `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`, `torch.set_float32_matmul_precision('highest')`. **Mandatory for:** Stage 1, Stage 2a, Stage 2b, and ALL `val128` / `dev-64` CE + `cohort150` greedy evaluations (plus optional `--strict-fp32` training flag and `--audit-strict-fp32` drift audit).
  - `fp32_tf32_train`: `dtype=torch.float32` for ALL weights, activations, gradients, and optimizer states; **only** `allow_tf32 = True` (`set_float32_matmul_precision('high')`) during matmul training steps in Stages 2c and 3. Never casts backbone weights to BF16 and never uses a custom `HybridRewireMLP` wrapper. Wall-clock `sec_per_step` is measured empirically on every run.

---

## 2. Stage 1 Spec — Per-Token CE / KL Decomposition (`scripts/run_phase_d_ce_decomp.py`)

### 2.1 Inputs & Arm Matrix
Runs in `strict_fp32` on `val128` (`128` problems):
1. **Gold SFT (`val128` Gold targets):** Base, Dense Gold (`ckpt-64`), Sparse Gold `s42` (`11n`), Sparse Gold `s43` (`12n`), **and** Sparse Gold `s43` with **4 late calculator-tag neurons reverted (`z_j → 0`)**.
2. **Self-Distilled `k=2` (`val128` `k=2` targets):** Base, Dense `k=2` (`ckpt-64`), Sparse `k=2 s42` (`19n`), Sparse `k=2 s43` (`20n`).
3. **Offline GRPO (`val128` untuned base greedy stream):** Base, Dense Offline-GRPO (`ckpt-64` teacher), Sparse Offline-GRPO `distill-r2` (`4n`) — computing **exact full-vocab per-token Forward KL** $D_{\text{KL}}(P_D \| P_M)_t$ in FP32.

### 2.2 Hard Invariants
- `abs(sum(delta_ce_c[c] for c in coarse) - total_delta_ce) < 1e-6`
- `abs(sum(delta_ce_c[c] for c in fine) - total_delta_ce) < 1e-6`
- `abs(total_delta_ce_dense - logged_phase_b_dense_ce_gain) < 1e-4` (proves exact sequence/tokenization match with Phases A–C!)
- For Offline GRPO: `k_t_base >= -1e-7` at every token, and `abs(overall_kl_recovery - 0.526) < 0.01`.

### 2.3 CLI & Output Schema
```bash
python scripts/run_phase_d_ce_decomp.py \
  --model-dir /workspace/neuron-audit/inputs/models/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --artifacts-root /workspace/neuron-audit/c-attribution \
  --out-dir /workspace/neuron-audit/c-attribution/phase-d/stage1_ce_decomp
```
Outputs:
- `ce_decomp_summary.json` (all coarse/fine tables, `post_equals_digit` sub-split, 1st-vs-2nd `<<`/`\` split, 95% problem-level bootstrap CIs, invariant checks).
- `per_token_gains_{arm}.npz` (compact FP32 arrays `[N_tokens]` of `g_dense`, `g_sparse`, `coarse_id`, `fine_id`, `prob_id` for downstream plotting).

---

## 3. Stage 2 Spec — Clean-Gold Counterfactual (`scripts/run_phase_d_clean_gold.py`)

### 3.1 Deterministic Dataset Cleaner (`clean_gold_solution`)
Applied identically to `gsm8k-train-512` and `val128` Gold targets:

```python
CALC_TAG_RE = re.compile(r'<<[^<>]*>>')
HASH4_RE = re.compile(r'\n*####\s*([^\n]+?)\s*$')

def clean_gold_solution(text: str, mode: Literal['nocalc', 'plain'], closing_template: str = '\n\nFinal answer: {ans}') -> str:
    m = HASH4_RE.search(text)
    assert m is not None, f'Missing #### in Gold target: {text[-80:]!r}'
    ans = m.group(1).strip()
    body = text[:m.start()]
    body_clean = CALC_TAG_RE.sub('', body)
    body_clean = re.sub(r'[ \t]{2,}', ' ', body_clean).rstrip()
    if mode == 'nocalc':
        return f'{body_clean}\n#### {ans}'
    elif mode == 'plain':
        return body_clean + closing_template.format(ans=ans)
    raise ValueError(mode)
```

**Hard Dataset Integrity Assertions (Checked on 512/512 train + 128/128 val BEFORE any training!):**
1. `'<<' not in cleaned and '>>' not in cleaned` for 100% of examples.
2. In `plain` mode: `'####' not in cleaned` for 100% of examples.
3. `true_math_extract(cleaned) == gold_number` for **100% (`512/512` + `128/128`)** of examples!
4. Dump 10 random side-by-side raw vs. cleaned diffs into `stage2_clean_gold/sample_diffs.txt` for manual inspection.

### 3.2 Sub-Stages & Configs
1. **Stage 2a — Base NLL Data Gate (`strict_fp32`, 30 sec):**
   - Score **`train-512`** Base NLL across the 3 candidate `plain` closings (`\n\nFinal answer: {ans}`, `\nTherefore, the answer is {ans}.`, `\nThe final answer is {ans}.`) and select the lowest-NLL template (zero `val128` selection!).
   - Report `val128` Base NLL read-only for `Raw Gold`, `Clean-Gold-NoCalc`, and the selected `Clean-Gold-Plain` in `data_gate.json`.
2. **Stage 2b — Dense Rank-1 LoRA (`strict_fp32`, Raw-Gold Repro Gate + 2 Clean Variants):**
   - Uses **exact sealed `pilot_eval.sft.optimizer_settings()`**: `AdamW(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`, **constant `LR=1e-4` (no warmup, no cosine)**, `max_grad_norm=1.0`, `64` steps, batch `8`, `sp.full_order` batch order.
   - **Raw-Gold Reproduction Gate:** Trains `raw_repro` first and asserts `|val128_delta_ce - 0.3951| ≤ 0.002` before running `nocalc` and `plain`.
   - Saves adapter, `config.json`, `steps.jsonl`, and full `responses.jsonl` **before** greedy eval.
   - Computes headroom-scaled sparse penalty:
     $$\lambda_{\text{clean}} = 6.0 \times 10^{-4} \cdot \frac{\Delta\text{CE}_{\text{dense}}(\text{clean})}{0.3951}$$
3. **Stage 2c — Sparse $L_0$ Rewiring (`fp32_tf32_train` → `strict_fp32` eval, sealed `RewireMLP`):**
   - Target arm: `Clean-Gold-Plain` (CLI `--sparse-variant plain|nocalc|both`, optional `--strict-fp32`).
   - Hyperparameters (matching Gold SFT & Playbook §2–3):
     - `rank = 1`, `read_lr = 3.0e-3`, `mask_lr = 0.10`, `l0_lambda = λ_clean`, `hc_beta = 2/3`, `hc_gamma = -0.1`, `hc_zeta = 1.1`, `log_alpha_init = 1.0`.
     - `steps = 1024` (16 epochs), **`sp.full_order` multi-epoch batch ordering**, exact `sp.lr_multiplier` cosine schedule, binary freeze at `step = 960` (deterministic gate `rm.set_gate(model, None)` installed **BEFORE** measuring `val_ce_before_fp32`!).
     - Saves `rewire_state.safetensors`, `steps.jsonl`, and `config.json` **immediately after training** (before eval or hardening assertion). Enforces `val_ce_after_fp32 - val_ce_before_fp32 < 0.002` (unless `--allow-hardening-drift`), logs `nz_in_target_band` (`4 <= nz <= 40`), `sec_per_step_first10`, `total_train_sec`, and archives `val128_responses.jsonl` + `cohort150_responses.jsonl`.
   - Post-train automatic diagnostics:
     - `val128` CE + Stage-1 per-token CE decomposition (`Clean-Gold` targets).
     - `val128` + `cohort150` `strict_fp32` dual scoring (`flexible-v3` + `True-Math`) + length + tag rates.
     - 3-Lens decoding (`Logit / J / R-Lens`, 18 formatting probes `max|z|`, layer-depth % in `L19–L27`).
     - Phase B1 activation shifts on the `28,152` shared base tokens (Delim/Numeric/Prose + overlap with Raw Gold `L6·N5466`, `L11·N4193`, `L25·N7470`, `L27·N1866`).

---

## 4. Stage 3 Spec — Three-Arm `Reset-L0` & Trained Random-$K$ Controls (`scripts/run_phase_d_random_k.py`)

### 4.1 Arm A vs. Arm B (`Reset-L0`) vs. Arm C (`Random-K`)
- **Arm A (Historical Reference):** Sealed strict-FP32 joint-discovery $L_0$ recovery percentages (`gold: [93.5, 95.7]`, `k2: [91.9, 91.7]`, `grpo: [52.6]`).
- **Arm B (`Reset-L0`, both seeds `s42` & `s43` per SFT regime + `distill-r2` for GRPO):** Load exact discovered binary survivor indices (`z_j = 1` frozen, `λ = 0`), call `reset_rewire_reads(model, seed=s)` (`A ~ N(0,1)/√d` gate-then-up, `B = 0`, fresh AdamW), and train under the exact same fixed recipe (`read_lr = 3.0e-3`, `16` epochs / `1,024` steps, `sp.lr_multiplier` schedule, final checkpoint only) in `fp32_tf32_train`. **A vs B** measures the joint-discovery optimization trajectory (+ TF32 drift); **B vs C** isolates pure neuron identity under matched precision, recipe, and history.
- **Optional `--audit-strict-fp32`:** Retrains `s43` `Reset-L0` and `layer_norm_matched` draw `m=0` with `allow_tf32=False` to measure TF32 drift directly on both discovered and random neurons (detecting any precision × neuron-set interaction).

### 4.2 Deterministic Random Mask Sampler (`sample_random_k_mask`)
Given a reference $L_0$ survivor set $S^*$ (with layer counts $\{n_L\}$ and `down_proj` column norms $\{v_j\}$), exclusion set $E$ (union of both seeds' $L_0$ survivors for that regime), and deterministic `draw_seed`:
- **Tier 1 (`layer_matched`, `M = 5` draws, `m = 0..4`, seeds `1000 + 17*m`):** For each layer $L$ with $n_L > 0$, sample $n_L$ distinct indices uniformly from `{0..8959} \ E_L`.
- **Tier 2 (`layer_norm_matched`, `M = 8` draws, `m = 0..7`, seeds `1500 + 17*m` — PRIMARY stronger control):** For each survivor $j^* \in S^*$ in layer $L$ with norm $\nu^* = \|\mathbf{v}_{j^*}\|_2$, build candidate pool $C(j^*) = \{j \notin E_L : |\nu_j - \nu^*| \le 0.10\,\nu^*\}$ (widen to `±0.15` only if $|C| < 20$; record realized norm ratio `mean(ν_rand / ν_star)` in manifest), and sample without replacement.
- **Optional GRPO (`--include-grpo`, `M = 5` draws, `K = 4`, seeds `3000 + 17*m`):** Matches `distill-r2` (`1` in L12 + `3` in L15, norm-matched to `N7187/N4904/N4851/N1841`). **REQUIRES `--grpo-train-stream`** pointing to the out-of-sample 512-question `PC-D1` stream (refuses to run if missing, equal to `val128`, or sharing any IDs with `val128`). Evaluates exact strict-FP32 Forward KL (no `.clamp_min(0)`) strictly on held-out `val128`, saves weights + `config.json` + `complete.json` per draw.

### 4.3 Option 2A Training & Evaluation (Zero `val128` Peeking & Exact Order Parity)
- **Primary (matched recipe, ALL Arm B & Arm C draws):** Train on all `512` train items at fixed `read_lr = 3.0e-3` for `16` epochs (`1,024` steps, **exact `sp.full_order` shared across every Arm B & Arm C run**, `sp.lr_multiplier` schedule, `λ = 0`, `z_j = 1` frozen). **No `val128` evaluation during training, no early stopping, no best-val checkpoint selection.** Save `final_rewire_state.safetensors` + `config.json` **immediately after training** (before eval!). Evaluate the **final checkpoint** in `strict_fp32` on:
  1. `val128` scalar CE & **Stage-1 per-token CE decomposition** (fine 6 buckets).
  2. `cohort150` greedy generation (`max_new_tokens = 1024`, left-padded FP32 batching) archiving **`cohort150_responses.jsonl`** before scoring with **both `flexible-v3` and `True-Math`**. Collapsed controls (`tokens_mean <= 10`) are recorded as flags without aborting the regime; `v3_ok_tm_miss > 0` returns exit code `2` at the end of `main()`.
  3. Static 18-probe `R-Lens max|z|` of the sampled $K$ neurons.
  4. **Subspace alignment to both $L_0$ seeds** (`compute_subspace_alignment_to_l0`): raw `down_proj` and transported R-Lens full `cos_spectrum`, `cos_theta1`, mean `cos_theta`, and subspace projection energy of $L_0$ into the candidate draw.
- **Timing Gate & Staged CLI:** `--stages arm_b,primary,lr_probe` supports running Arm B first; writes `timing_projection.json` right after the first Arm B run (optional `--max-projected-hours` clean stop).
- **Secondary (Option 2A LR sensitivity on internal `448/64` split):** Carve deterministic `448 opt-train / 64 dev` from `train-512` (`seed = 2026`, `val128` untouched). Sweep `read_lr ∈ {1.0e-3, 3.0e-3, 1.0e-2}` across `3` predetermined `layer_norm_matched` draws (seeds `5000 + 17*p`, final checkpoint evaluated on `dev-64` in `strict_fp32`). Select `dev_best_lr` minimizing mean `dev-64` CE. If `dev_best_lr != 3.0e-3`, retrain `M = 5` secondary `layer_norm_matched` draws on all `512` train items at `dev_best_lr` (final ckpt) and report alongside primary regardless of outcome.
- **Idempotency:** Each Arm B reset and Arm C draw writes `complete.json`; re-running skips completed runs automatically.

### 4.4 Statistical Summary Output (`random_k_summary.json`)
For each `(regime, tier)`:
- `ce_recovery_pct`: **individual draw values**, `mean, std, min, max`.
- `primary_vs_reset_l0` (Arm B vs Arm C) and `reference_vs_historical_l0` (Arm A vs Arm C):
  - `gap_pp_l0_minus_random`
  - **Both** `mann_whitney_one_sided_greater` and `mann_whitney_two_sided` exact combinatorial `p`-values (`M=8` → `p_two_sided_min = 2/45 = 0.0444 < 0.05`; `M=5` → `p_one_sided_min = 1/21 = 0.0476 < 0.05`).
  - For 1-seed GRPO (`M=5`): both Mann-Whitney fields set to `null` with `"statistical_note": "descriptive_only_n1_seed_requires_m20_for_exact_p_lt_0.05"` (no noisy `z`-score).
- `subspace_alignment_summary`: `raw_cos_theta1_max_{mean,max}`, `rlens_cos_theta1_max_{mean,max}`, and `pearson_r_rlens_cos_vs_recovery`.
- `cohort150_true_math_acc` & `cohort150_tokens_mean`: individual values + `mean, std`.

---

## 5. CPU Verification Suite (`tests/test_phase_d_contracts.py`)

Before touching any GPU, `pytest tests/test_phase_d_contracts.py` MUST pass 100% on CPU:
1. **`test_ce_decomp_additivity`:** Synthetic per-token losses verify `sum(delta_ce_c) == total_delta_ce` to `1e-6` for both `coarse` (3) and `fine` (6) views, and `ratio_suppressed_reason` triggers when `dense_gain < 0.005`.
2. **`test_token_taxonomy_partition`:** Every token in real GSM8K Gold + `k=2` samples maps to **exactly 1** coarse bucket and **exactly 1** fine bucket; verifies `post_equals_digit` vs. `post_calc_copy_digit` on `"50/2 = <<50/2=25>>25"`.
3. **`test_clean_gold_all_640_real_problems`:** Runs `clean_gold_solution` (`nocalc` & `plain`) on actual GSM8K examples, asserting zero `<<`/`>>`, zero `####` in `plain`, and `100%` `True-Math` gold-answer preservation.
4. **`test_random_k_sampler_and_mann_whitney`:** Verifies exact layer histogram match, zero intersection with excluded $L_0$ IDs, `±10%` norm tolerance in Tier 2, separate `nearest_fallback_count` tracking, deterministic reproducibility, and exact Mann-Whitney U `2 vs 5` one-sided `p = 1/21` and `2 vs 8` two-sided `p = 2/45 < 0.05`.
5. **`test_subspace_alignment_to_l0_identities`:** Pure-numpy verification of `compute_subspace_alignment_to_l0` including full `cos_spectrum` on identical (`1.0`), orthogonal (`0.0`), and 45°-rotated (`cos(π/4)`) vectors in both raw and R-Lens space.
6. **`test_dual_scorer_zero_false_positives` & `test_score_dual_non_crashing_collapsed_flag`:** Verifies `**75**` and multi-number closing sentences pass `True-Math` with `v3_ok_tm_miss == 0`, and degenerate 2-token controls flag `collapsed_control=True` without crashing when `strict_invariants=False`.
7. **`test_internal_dev_split_and_full_order_parity`:** Verifies deterministic disjoint `448/64` internal split and `sp.full_order` epoch-1 exact / epoch-2 reshuffled ordering.
8. **`test_sealed_rewire_fp32_frozen_mask_and_reset`:** On a tiny toy transformer using sealed `pilot_eval.rewire_module.install`, verifies all base and `rewire_*` params stay `float32`, step-0 exact equivalence (`B = 0`), frozen binary mask leaves `log_alpha` frozen, active `B` rows receive **nonzero** grad while inactive rows stay **exact `0.0`**, and `reset_rewire_reads` deterministically resets `A` and zeroes `B`.
9. **`test_stage2c_freeze_step_no_cache_crash`:** Runs Stage 2c `_run_sparse_l0_loop` for `total_steps=4, freeze_step=2` on a toy LM with `SharedMaskCache`, proving `ce_before` does not crash after `cache.clear()` and `hardening.json`, `rewire_state.safetensors`, `steps.jsonl`, and `config.json` are all written cleanly.
