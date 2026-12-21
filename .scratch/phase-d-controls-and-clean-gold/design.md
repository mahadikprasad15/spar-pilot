# Phase D Design — Objective Decomposition, Clean-Gold Counterfactual, and Trained Random-K Controls

**Date:** 2026-12-20  
**Track:** `gsm8k-spar / 03-phase-d-controls-and-clean-gold`  
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (28 layers × 8,960 MLP neurons = 250,880 neurons)  
**Target Codebase:** `mahadikprasad15/spar-pilot` (`scripts/run_phase_d_*.py`)  
**Builds On:** Phases A–B (Gold & Self-Distilled `k=2` Sparse Rewiring + Causal Suite) and Phase C ([PHASE_C_DESIGN.md](../02-offline-grpo-sparse-rewiring/PHASE_C_DESIGN.md), `distill-r2` 4-neuron Offline-GRPO core)

---

## 1. Executive Summary & Research Questions

Phases A–C established that **4–20 frozen-write binary MLP neurons (`0.0016%–0.008%`)** recover **91–96%** of dense SFT cross-entropy (CE) gain and **52.6%** of dense Offline-GRPO KL divergence, revealing a sharp split between Gold SFT (late-layer `6.3σ` formatting hubs, `2.40×` delimiter-to-prose activation skew, `−5.3 pp` true-math accuracy), Self-Distilled SFT `k=2` (`3.3σ`, balanced `1.15×` prose/delimiter shift, `+4.0 pp` true-math), and Offline GRPO (`0%` late hubs, `L12/L15` mid-layer core).

Three decisive scientific questions remain open before publication—and together they close every major gap reviewers raise:

1. **D-Q1 (Per-Token Objective Decomposition — *Where does the recovered CE/KL actually come from?*):**  
   Does Sparse SFT recover 95% of Dense CE uniformly across **formatting syntax, EOS/newlines, pure digits, math operators, and reasoning prose**—or does it recover `~99%` of formatting/prose while missing a chunk of numerical (`digits_only` / `post_equals_digit`) adaptation? And in Offline GRPO, which token categories sit inside the **4-neuron `52.6%` KL core** vs. the **`47.4%` distributed mid-layer tail**?
2. **D-Q2 (Clean-Gold Counterfactual — *Is Gold's accuracy drop caused by foreign markup or terse human phrasing?*):**  
   Human GSM8K solutions have the highest base-model NLL (`0.580` vs. `k=2`'s `0.360`) and contain foreign markup (`<<expr=val>>` calculator tags, `####` delimiters). If we **deterministically strip** `<<...>>` (and optionally replace `####` with the base model's own lowest-NLL closing line) while keeping **exact human wording and terse ~100-token length unchanged**, does Gold SFT stop hurting math and stop recruiting `6.3σ` late formatting hubs—or does terse human phrasing *still* compress length and degrade accuracy?
3. **D-Q3 (Trained Random-$K$ Controls — *Is $L_0$ neuron selection causally necessary, or can any $K$ same-layer / same-norm neurons match it?*):**  
   We already proved $L_0$'s surviving subspaces beat 200 layer-matched random real-neuron draws *geometrically* (`p = 0.005–0.04`). Now we test **trained** Rank-1 read edits on frozen random masks of identical size $K$ (matched by **layer histogram** AND by **layer + `down_proj` column norm**), comparing `val128` CE recovery, per-token CE decomposition, `cohort150` `True-Math` accuracy, and response length.

---

## 2. How the 3 Experiments Connect Into One Causal Pipeline

```text
Stage 1: Per-Token CE/KL Decomposition (~5–8 min, strict FP32, zero training)
  ├── Quantifies exact additive CE/KL share of syntax_markup, newlines_eos,
  │   digits_only (incl. post_equals_digit), math_ops, discourse, prose
  └── Verifies which exact Gold markup tokens dominate Gold's 0.395-nat CE drop
             │
             ▼
Stage 2: Clean-Gold Counterfactual (~5 min Dense FP32 + ~25–35 min Sparse FP32+TF32)
  ├── 2a. Data Gate (30s): Base NLL of Raw Gold (0.580) vs Clean-Gold-NoCalc vs Clean-Gold-Plain
  ├── 2b. Dense LoRA (64 steps, strict FP32) on BOTH variants -> val128 CE + cohort150 True-Math & length
  └── 2c. Sparse L0 (sealed RewireMLP, FP32+TF32 train, strict FP32 eval, headroom-scaled λ) on winning variant
          -> 3-Lens 18-probe score + Layer depth + B1 activation shifts + Stage-1 CE decomp
             │
             ▼
Stage 3: Three-Arm Reset-L0 & Random-K Controls (Option 1B + 2A; sealed RewireMLP, FP32+TF32 train, strict FP32 eval)
  ├── Arm A (Historical Ref): Sealed strict-FP32 joint-discovery L0 runs (s42 & s43)
  ├── Arm B (Reset-L0, both seeds): Exact L0 IDs reset (A~N(0,1)/√d, B=0) & retrained fixed 3e-3, 16 ep, final ckpt
  ├── Arm C Primary (Random-K, zero val128 peeking): M=5 Layer-Matched + M=8 Layer+Norm-Matched
  │   for Gold (K=12) & k=2 (K=19), fixed 3e-3, 16 ep, final ckpt (+ raw & R-Lens subspace angles to L0)
  ├── Arm C Secondary (Option 2A): 3-draw × 3-LR sweep on internal 448/64 dev split; if best_lr != 3e-3,
  │   precommit to retraining M=5 secondary arm on all 512 train items at dev_best_lr
  └── Optional GRPO (K=4, 1 seed): Arm B Reset-L0 + M=5 Layer+Norm-Matched Forward-KL (descriptive only)
```

---

## 3. Detailed Design of Each Stage

### 3.1 Stage 1 — Per-Token CE / KL Objective Decomposition

**Why this matters:** Connects our 3 existing mechanistic measurements (*Lens decoding*, *Activation shifts*, *Causal ablations*) directly to the training objective itself.

- **Exact Additive Decomposition (SFT Arms):** On each regime's exact `val128` target response tokens ($N = \sum_c N_c$, prompt tokens excluded), compute per-token negative log-likelihood $\mathcal{L}_M(t) = -\ln P_M(y_t \mid x, y_{<t})$ for Untuned Base ($B$), Dense LoRA ($D$), and Frozen-Binary Sparse ($S$). Define $g_t^D = \mathcal{L}_B(t) - \mathcal{L}_D(t)$ and $g_t^S = \mathcal{L}_B(t) - \mathcal{L}_S(t)$. For every disjoint category $c$:
  - **Additive contribution to total CE gain:** $\Delta\text{CE}_c^M = \frac{1}{N}\sum_{t \in c} g_t^M$ (guarantees $\sum_c \Delta\text{CE}_c^M = \Delta\text{CE}_{\text{total}}^M$ identically).
  - **Share of Dense gain:** $w_c^D = \Delta\text{CE}_c^D / \Delta\text{CE}_{\text{total}}^D$.
  - **Per-token mean gain within category:** $\bar{g}_c^M = \frac{1}{N_c}\sum_{t \in c} g_t^M$.
  - **Category recovery ratio:** $R_c = \Delta\text{CE}_c^S / \Delta\text{CE}_c^D$ (reported only when $\Delta\text{CE}_c^D \ge 0.005$ nats; otherwise report raw NLLs and absolute deltas).
- **Exact Per-Token Forward-KL Decomposition (Offline GRPO):** On the `val128` base-rollout stream, replace $\mathcal{L}_M(t)$ with exact full-vocab $k_t^M = D_{\text{KL}}(P_D(\cdot \mid x, y_{<t}) \,\|\, P_M(\cdot \mid x, y_{<t}))$ for $M \in \{B, S\}$. Since $k_t^B \ge 0$ everywhere, $R_c^{\text{KL}} = \sum_{t\in c}(k_t^B - k_t^S) / \sum_{t\in c} k_t^B$ cleanly shows which token types live in the 4-neuron `52.6%` core vs. the `47.4%` distributed tail.
- **Two Token-Category Views (Zero Extra Forward Passes):**
  - **View A (3 Coarse Phase-B1 Buckets):** `formatting_delim`, `numeric_op`, `reasoning_prose` — 1-to-1 match with Phase B1 activation shifts.
  - **View B (6 Fine Disentangled Buckets):**
    1. `syntax_markup` (`<<`, `>>`, `####`, `\`, `boxed`, `**`, `###`, `{ } [ ]`)
    2. `newlines_eos` (`\n`, `\n\n`, `<|im_end|>`) — isolates Gold's brevity/stopping gain from calculator tags.
    3. `digits_only` (`0–9` pure numeric tokens), further tagged as `post_equals_digit` (immediately following `=` or `<<...=`) vs. `other_digit` (copied/prompt digits).
    4. `math_ops` (`+`, `-`, `*`, `/`, `=`, `$`, `%`, `(`, `)`).
    5. `discourse_transitions` (first 1–2 tokens after `\n` or sentence start: `Step`, `Therefore`, `So`, `First`, `Next`, `Finally`, `Additionally`, etc.).
    6. `reasoning_prose_body` (all remaining English tokens).
- **Bonus Checks:**
  1. **1st-vs-2nd+ occurrence CE recovery** on `<<` and `\` (tests *Initiation > Maintenance* in CE space).
  2. **Causal cross-check on Gold `s43`:** Run Stage 1 on Gold `s43` with the **4 late calculator-tag neurons ablated** — verifies whether its `+0.0451` CE loss lands ~100% in `syntax_markup` and ~0% in `digits_only`!
- **Uncertainty:** **95% problem-level paired bootstrap CIs** (`10,000` resamples over the `128` questions — never naive token-level bootstrap, which ignores within-solution correlation).
- **Guardrails on Interpretation:** Remember CE decomposition is *teacher-forced*; early trajectory-opening neurons (`L18·N1900`, first `<<` in `L25·N7470`) can have small total teacher-forced CE share despite large autoregressive leverage.

---

### 3.2 Stage 2 — Clean-Gold Counterfactual (Deterministic Markup Stripping)

**Why deterministic stripping beats alternatives:**
- **Never delete arbitrary high-CE tokens:** Result digits and key words are also high-CE; threshold deletion destroys grammar and arithmetic.
- **Never rewrite Gold with an LLM:** Rewriting simultaneously alters markup, length, phrasing, and step granularity, confounding the test into Self-Distilled SFT.
- **Deterministic surgical stripping on `gsm8k-train-512` and `val128`:** In GSM8K Gold solutions, `50/2 = <<50/2=25>>25 points` always repeats the result immediately after `>>`. Stripping `<<[^<>]*>>` leaves `50/2 = 25 points` — 100% grammatical, zero meaning lost, exact same human wording and terse step structure.

**Two Clean-Gold Variants:**
1. **`Clean-Gold-NoCalc`:** Strip `<<[^<>]*>>` only (plus normalize double spaces created by removal); keep `\n#### <ans>` untouched. *Exact data-side twin of our Phase B2 4-neuron `+5.5 pp` ablation.*
2. **`Clean-Gold-Plain`:** Strip `<<[^<>]*>>` **and** replace `\n#### <ans>` with the untuned base model's lowest-NLL native closing template on **`train-512`** (never `val128`!; tested objectively across `\n\nFinal answer: <ans>`, `\nTherefore, the answer is <ans>.`, and `\nThe final answer is <ans>.`). *Removes ALL GSM8K-specific markup while holding human wording and terseness 100% fixed.*

**Staged Execution & Decision Gate:**
- **Stage 2a (Data Gate — 30 sec, no training):** Select the `plain` closing on **`train-512`** Base NLL, then report `val128` Base NLL read-only for `Raw Gold`, `Clean-Gold-NoCalc`, and `Clean-Gold-Plain`. Verify 100% of stripped targets still pass gold-answer extraction cleanly.
- **Stage 2b (Dense Rank-1 LoRA — ~7 min total, strict FP32):** First run a **Raw-Gold 2b reproduction gate** (`|ΔCE_dense - 0.3951| ≤ 0.002`) using exact sealed `sft.optimizer_settings()` (`betas=(0.9, 0.999)`, **constant** `LR=1e-4`, no warmup/cosine, `sp.full_order` batch order). Only after it passes, train both `Clean-Gold-NoCalc` and `Clean-Gold-Plain`, saving adapters + `config.json` + `responses.jsonl` before greedy eval.
- **Stage 2c (Sparse $L_0$ Rewiring — FP32+TF32 train → strict FP32 eval, sealed `RewireMLP`):** Run on `Clean-Gold-Plain` (or both!), using headroom-scaled $\lambda = 6.0\times 10^{-4} \cdot (\Delta\text{CE}_{\text{clean}} / 0.3951)$, `read_lr = 3.0e-3`, `mask_lr = 0.10`, `1,024` steps (`sp.full_order` multi-epoch order, exact `sp.lr_multiplier` schedule, freeze at `960` with deterministic gate swapped in **before** `ce_before`!). Weights, `steps.jsonl`, and `config.json` are saved **before** hardening assertion (`ΔCE < 0.002`) and greedy eval (`responses.jsonl`).

**Interpreting Outcomes:**
- *Outcome A (Markup is primary):* `Clean-Gold-Plain` Dense & Sparse recover accuracy to/above Base (`≥71%`) and sparse style intensity drops `6.3σ → ~3σ`.
- *Outcome B (Separable dual tax):* Late `<<>>`/`####` hubs vanish and accuracy rises partially (`+3–5 pp`), yet answers remain compressed (`~110–130 tok`, `L11·N4193` brevity survives) and stay below `k=2` → cleanly separates the **markup imitation tax** from the **terseness/human-phrasing penalty**.

---

### 3.3 Stage 3 — Three-Arm `Reset-L0` & Trained Random-$K$ Controls (Option 1B + Option 2A)

**Why a 3-Arm Design (Isolating Neuron Identity From Both Precision AND Optimization History):**
Comparing Historical $L_0$ (joint discovery across 250,880 neurons in strict FP32) directly against Random-$K$ (fixed-set training from scratch in a different precision) confounds **neuron identity** with both **numerical precision** and **optimization trajectory**. We separate all three cleanly using the **exact sealed `pilot_eval.rewire_module.RewireMLP`** in **Option 1B (`FP32+TF32` training → strict FP32 eval; zero BF16 casting; `--strict-fp32` toggle + `--audit-strict-fp32`)**:

| Arm | Neuron Identities | Optimization History | Precision | Role |
|---|---|---|---|---|
| **A — Historical $L_0$** | Discovered (`s42`, `s43`) | Joint pruning + training | Strict FP32 | Sealed Phase A–C reference |
| **B — `Reset-L0` (both seeds)** | Same discovered IDs | Reset (`A~N(0,1)/√d, B=0`) & fixed-set training | FP32+TF32 | Isolates trajectory (**A vs B**) & provides matched baseline (**B vs C**) |
| **C — `Random-K`** | Random matched non-survivors | Reset & identical fixed-set training | FP32+TF32 | Tests whether discovered identities beat arbitrary matched sites |

**Two-Tier Random-$K$ Controls (Parallel to Our Real-Neuron Anisotropic Null):**
- **Tier 1 — `layer_matched` (`M = 5` draws per SFT regime):** Matches exact per-layer neuron counts of Gold `s43` (`K = 12`) and Self-Distilled `k=2 s42` (`K = 19`), strictly excluding the union of both $L_0$ seeds' survivor IDs.
- **Tier 2 — `layer_norm_matched` (`M = 8` draws per SFT regime — PRIMARY stronger control):** Within each layer $L$, samples random non-survivor neurons whose `down_proj` norm `‖v_j‖` falls within `±10%` of the matched $L_0$ survivor's column norm (widened to `±15%` only if `<20` candidates exist; realized norm ratio logged).
- **Optional GRPO (`M = 5` draws, `K = 4`):** Matches Offline-GRPO `distill-r2`'s `1` neuron in L12 + `3` in L15 under exact full-vocab Forward KL (+ Arm B `Reset-L0` on `distill-r2`). **REQUIRES separate out-of-sample `--grpo-train-stream` (`PC-D1` 512-q pool)** with zero ID overlap against `val128` stream! **Explicitly descriptive only** (a single seed needs `M ≥ 20` draws for exact $p < 0.05$; no noisy $z$-score).

**Subspace Alignment Audit (No Artificial Filtering):**
Rather than barring random neurons that happen to align with $L_0$ (which would bias the null), we leave random draws completely unbiased and **log raw `down_proj` + transported R-Lens full principal-angle spectrum (`cos_spectrum`), `cos_theta1`, mean `cos_theta`, and subspace projection energy of $L_0$ into each draw** against both $L_0$ seeds on every draw.

**Option 2A Fairness Contract (Zero `val128` Peeking & Exact Order Parity):**
- **Primary (matched recipe):** All Arm B and Arm C draws train on all `512` train items at fixed `read_lr = 3.0e-3` for `16` epochs (`1,024` steps, **exact `sp.full_order` multi-epoch order shared across all arms**, exact `sp.lr_multiplier` cosine schedule, `λ = 0`, `z_j = 1` frozen). Only the **final step-1024 checkpoint** is evaluated on untouched `val128` + `cohort150`, with weights & `config.json` saved **before** eval and full `responses.jsonl` archived.
- **Secondary (LR sensitivity):** Deterministically partition `train-512` into an internal `448 train / 64 dev` split (`val128` never touched!). Sweep `read_lr ∈ {1e-3, 3e-3, 1e-2}` across `3` predetermined `layer_norm_matched` draws; pick the LR minimizing mean `dev-64` CE. If `dev_best_lr != 3e-3`, precommit to retraining `M = 5` secondary `layer_norm_matched` draws on all `512` train items at `dev_best_lr` (final ckpt) and reporting **both** primary and secondary regardless of outcome.
- **Note on historical `val128` exposure:** Because `val128` informed earlier Phases A–C design choices, `cohort150` (`True-Math` acc + length) serves as the key untouched behavioral confirmation.

**Statistical Power & Reporting:**
- With 2 $L_0$ seeds vs. **`M = 8` `layer_norm_matched` draws**, complete separation yields exact **two-sided Mann-Whitney `p = 2/45 = 0.0444 < 0.05`** (and one-sided `p = 1/45 = 0.0222`).
- With 2 $L_0$ seeds vs. **`M = 5` `layer_matched` draws**, complete separation yields exact **one-sided Mann-Whitney `p = 1/21 = 0.0476 < 0.05`** (two-sided `p = 2/21 = 0.0952`).
- Always report **individual draw scores, mean/SD/min/max, effect-size gap, and both one-sided (`greater`) & two-sided exact Mann-Whitney `p`-values** (for both **Arm B vs C** primary and **Arm A vs C** historical reference).

---

## 4. Lessons From Earlier Failures (Hard Guardrails Built Into Phase D)

Every major failure from Phases A–C and EM (`SPARSE_REWIRING_PLAYBOOK.md`, `PHASE_C_DESIGN.md`) is explicitly guarded against:

| Past Failure / Lesson | Root Cause | Phase D Guardrail |
|---|---|---|
| **BF16 greedy eval drifted untuned GSM8K by ~25 pp** *(Sampling SFT Pilot)* | BF16 rounding flips greedy argmax ties across 250-token chains | **Option 1B:** Backbone loads and **stays in `torch.float32` forever** (zero BF16 casting anywhere; uses sealed `pilot_eval.rewire_module.RewireMLP`). Training enables TF32 matmul flag (`allow_tf32=True`, toggleable via `--strict-fp32`); **ALL evaluations** run in strict IEEE FP32 (`allow_tf32=False`). Optional `--audit-strict-fp32` directly measures TF32 drift on both a discovered (`s43` Reset-$L_0$) and a random draw. |
| **Hard-Concrete `+1.599` background cloud blocked reopening** *(Phase C `distill attempt-1`)* | `mask_lr=0.05` over 320 steps floored bulk `log_alpha` at `-5.4` (`5,482` random bg neurons) | Stage 2c (`Clean-Gold` Sparse $L_0$) uses `1,024` steps, `read_lr=3e-3`, `mask_lr=0.10` (exact `sp.lr_multiplier` schedule), logs `med_log_alpha`, `exp_act`, and `hardening.json` (`val_ce_before_fp32` vs `val_ce_after_fp32`). |
| **Validation-set selection bias on Random-$K$** *(Phase D pre-code review)* | Early stopping & LR sweep on `val128` peeks at the reported evaluation split | **Option 2A:** Primary comparison uses fixed `read_lr=3e-3`, 16 epochs, final checkpoint only (zero `val128` peeking). Secondary LR sweep runs on an internal `448/64` split of `train-512` across 3 draws. |
| **Sampled-token `kl_k3` exploded `647×`–`2.69×10⁸`** *(Phase C `r1`/`r2`)* | Off-policy ratio `μ/π` explodes when rejecting low-prob pool tokens | Stage 1 GRPO decomposition and optional Stage 3 GRPO control compute **exact full-vocab KL in FP32** only—never `kl_k3`. |
| **`flexible-v3` rejected `**bold**` & multi-number closings** *(Phase B2 `L26·N678`)* | Regex `[+=*/]` filter rejected `*` in `**75**` | Every greedy eval in Stages 2 & 3 logs **BOTH `flexible-v3` AND gold-blind `True-Math`** (`0` false positives), plus `capped`, `tokens_mean`, `<<>>`, `####`, and LaTeX rates. |
| **Silent `_greedy_probe` key bug (`len=0.0`) & `runner=None` stop bug** *(Phase C `r1` & `distill-r2`)* | Key name mismatch (`mean_completion_tokens` vs `tokens_mean`) and uninitialized teardown runner | Phase D scripts are self-contained with unit-tested JSON schemas, hard invariants (`tokens_mean > 0`, `abs(sum(delta_ce_c) - total_ce) < 1e-4`), and idempotent per-arm checkpoint/resume (no giant fragile chain wrapper or redundant 20-min qualification!). |
| **`transformers 5.x` vs `4.x` tiny FP32 drift broke strict `1e-9` guard** *(Phase C `attempt-1`)* | Container upgraded `transformers` to `5.27` | Pin exact `torch==2.9.0+cu128` + `transformers<5` in Pod bootstrap; log `transformers.__version__` & `torch.__version__` in every output manifest. |
| **Low-LR mask starvation** *(EM 1.5B pilot)* | Dropping low-rank `read_lr` 10× while keeping `mask_lr=0.1` slammed gates shut | Keep `read_lr = 3.0e-3` paired with `mask_lr = 0.10` in Stage 2c, and run the explicit LR sanity check (`1e-3 / 3e-3 / 1e-2`) in Stage 3. |

---

## 5. Compute Budget, Preflight & Staged Execution Order (1× A100-80GB)

> **Lightweight Preflight (replaces the legacy 20-min `c_attribution_chain.py` qualification wrapper):** Every script runs a ~5-second `preflight_check()` (packages + `transformers<5` + every required path exists; zero silent skips), plus Stage 1 enforces `|ΔCE_dense - logged| < 1e-4` & `|kl_rec - 0.526| < 0.01`, Stage 2b enforces the Raw-Gold `0.3951` reproduction gate, and Stage 3 logs `timing_projection.json` immediately after the very first Arm B run!

> **Self-consistent Stage 3 timing note:** Stage 3 executes **4 Arm B + 26 Arm C primary + up to 18 LR-probe + up to 10 secondary** frozen-mask runs (each ~`1,024` steps × 8 microbatches + 150-item greedy eval). Do **NOT** rely on fixed guesses before measuring true `sec_per_step` on the target A100! Run `--stages arm_b` first with `--max-projected-hours` to measure exact wall time per run before launching `--stages primary` and `--stages lr_probe`.

| Stage | Precision Mode | Count / Work | Go/No-Go Gate |
|---|---|---|---|
| **Preflight** | CPU (`pytest`) | `test_phase_d_contracts.py` + `test_rewire_module.py` | 100% pass (incl. `peft` installed) |
| **1. Per-Token CE/KL Decomp** | Strict FP32 | Pure forward passes (~5–8 min) | Enforces `|ΔCE - logged| < 1e-4`, `kl >= -1e-7`, `|kl_rec - 0.526| < 0.01` |
| **2a–2b. Clean-Gold Gate + Raw-Repro + 2× Dense LoRA** | Strict FP32 | 3× 64-step LoRA (~7–10 min) | Raw-Gold `|ΔCE - 0.3951| ≤ 0.002` before trusting clean variants |
| **2c. Clean-Gold Sparse $L_0$ + Lenses + B1** | FP32+TF32 train / strict FP32 eval | 1× 1,024-step run (measure `sec_per_step_first10`) | Freeze drift `< 0.002` & `4 ≤ nz ≤ 40` |
| **3. Arm B (`--stages arm_b`) → Primary (`--stages primary`) → Probe (`--stages lr_probe`)** | FP32+TF32 train / strict FP32 eval | 4 + 26 + 18 (+10 sec) runs; **extrapolate from run #1!** | Check `timing_projection.json`, then B vs C (identity) & A vs B (trajectory) |
| **3-opt. GRPO (`--include-grpo`)** | FP32+TF32 train / strict FP32 eval | 1 + 5 × 320-step runs (requires disjoint `PC-D1` stream) | Descriptive only (`n=1` seed) |
