# Phase E Design — Cross-Family & Full-Dataset Scaling on Llama-3.1-8B-Instruct (Gold SFT + Gated Sampling-SFT `k=2`)

**Date:** 2026-12-23  
**Track:** `gsm8k-spar / 04-phase-e-llama8b-full-gsm8k`  
**Base Model:** `meta-llama/Llama-3.1-8B-Instruct` (pinned rev `0e9e39f249a16976918f6564b8830bc894c89659`; 32 layers × 14,336 MLP neurons = `458,752` neurons; `d_model = 4,096`)  
**Target Codebase:** `mahadikprasad15/spar-pilot` (branch `sparse-rewiring/phase-e`, `scripts/run_phase_e_*.py`, `pilot_eval/phase_e_common.py`)  
**Builds On:** Phases A–D on `Qwen/Qwen2.5-1.5B-Instruct` (`512` train / `128` val / `test-1319`) and Phase E Step 0 Headroom Probe (`headroom_probe_summary.json`, `b1cf2a6`)

---

## 1. Executive Summary & Research Questions

Phases A–D on `Qwen/Qwen2.5-1.5B-Instruct` (`512` train examples) revealed a sharp mechanistic and behavioral dissociation between **Gold SFT** and **Sampling-SFT (`k=2`)**, verified across all `23` models on full GSM8K `test-1319`:
- **Gold SFT** compressed answers (`227t → 139t`), dropped accuracy `−9.63 pp` (`71.65% → 62.02%`, `p < 1e-4`), and collapsed specifically on high computational depth (`5+` steps: `−17.57 pp`, `q = 0.0001`; `DAG depth 5+`: `−23.88 pp`). Crucially, `Reset-L₀` beat **all 8/8 `Random LNM` controls** (`p = 0.022` one-sided / `0.044` two-sided) on **6 of 9** teacher-fidelity metrics (Experiment C), proving neuron identity causally reproduces *how* Dense Gold alters behavior.
- **Sampling-SFT `k=2`** avoided depth collapse (`q = 0.64–0.97`) and showed directional lift on `%` / `\$` / implicit problems, **but** trained on only `477` examples it remained flat overall (`70.81%` vs `71.65%` Base, `p = 0.536`), leaving open whether full-scale training produces a genuine headline gain and a clean `L₀` vs `Random LNM` separation on beneficial reasoning updates.

Phase E scales the study **`5.3×` in parameters**, **`1.83×` in MLP neurons**, **`13.7×` in training data (`7,000` full GSM8K train)**, and **across model families** to `meta-llama/Llama-3.1-8B-Instruct` using a fast **BF16 + SDPA training / vLLM evaluation** stack.

### Step 0 Headroom Probe (Already Verified — Clear GO)
Executed on RunPod via vLLM BF16 (`437.3s` total wall time; archived at `phase-e/headroom_probe/meta-llama--Llama-3.1-8B-Instruct/`):
- **GSM8K `test-1319` (`66.4s`):** `True-Math = 77.03%` (`1,016/1,319`, **`22.97 pp` headroom**), `flexible-v3 = 73.31%`, `len = 241.8t`, `cap = 9`, `repetition_loops = 0`. Hard-tail headroom is large: `5+ steps = 66.7%` (`33.3 pp` headroom), `DAG depth 5+ = 68.7%`, `% = 71.0%`, `÷ = 72.3%`.
- **Zero Native Markup Confound:** `calc_tag = 0.0%`, `hash4 = 0.0%`, **`latex = 0.0%`**, `bold = 3.1%` — pure plain-English reasoning, eliminating Qwen2.5's LaTeX distribution shift.
- **Train Rollout Yield (`N=512 × G=8`, `T=0.7`, `172.5s`):** `pass@1 = 82.35%`, **`pass@2 = 89.03%`** (projects `~6,230` valid `k=2` train targets out of `7,000`), `pass@8 = 94.92%`. Notably, **`mean_len_correct = 221.8t` vs `mean_len_wrong = 279.6t`** (correct rollouts are `57.8t` *shorter* than wrong ones, opposite to Qwen2.5's verbosity trap!).
- **`MATH-500` OOD (`66.0s`, `cap=1536`):** `43.80%` (`56.2 pp` headroom; `L1 76.7% → L5 19.4%`) — cheap ceiling-free OOD check (`66s`/model).
- **Official Neuronpedia Lenses Verified:** Pre-hosted 1,000-prompt `J-Lens` and `R-Lens` (`neuronpedia/jacobian-lens/llama3.1-8b-it/`, `31 × [4096, 4096]` FP16, `992 MB` each, `0` non-finite tensors).

### Core Research Questions
1. **E-Q1 (Cross-Family & Full-Data Gold Replication):** On an `8B` Llama-3.1 model trained on **all `7,000` GSM8K examples**, does Gold SFT still compress into `O(10–30)` frozen-write binary neurons (`<0.01%` of `458,752`), still exhibit the **computational-depth collapse** (Exp B: `5+ steps` / `DAG depth 5+` dropping sharply while `1–2 steps` / `pure_additive` survive), and still show **`Reset-L₀` beating all `8/8` `Random LNM` draws** on teacher-fidelity metrics (Exp C) and `val473` CE recovery?
2. **E-Q2 (Gated Full-Data Sampling-SFT `k=2`):** Does scaling `k=2` from `477` to **`~6,230` clean plain-English native targets** (where correct rollouts are naturally concise rather than bloated) produce a **genuine accuracy lift above Untuned Base (`77.03%`)** on full `test-1319` (and `MATH-500` OOD)? **If and only if Dense `k=2` beats Base**, do `O(15–40)` sparse $L_0$ neurons capture that gain and separate cleanly from `M=8` `Random LNM` controls?

### Explicit Scope Boundaries (User-Approved)
- **IN SCOPE:**
  - **Track 1 (Unconditional): Gold SFT** — Dense LoRA + `2× Sparse L₀` (`s42`, `s43`) + `2× Reset-L₀` (`s42`, `s43`) + `8× Random LNM` (`m0..m7`), trained on full `7,000` GSM8K train, evaluated on full `test-1319` (`+ MATH-500`), `val473` CE decomposition, CPU Experiments A/B/C, and Neuronpedia `J/R-Lens` decoding + subspace/SVD audit.
  - **Track 2 (Gated): Sampling-SFT `k=2`** — Generate `k=2` rollouts on full `7,000` train + `473` val, train **Dense `k=2` LoRA**, evaluate on full `test-1319` (`+ MATH-500`), and run the **Go/No-Go Gate vs Untuned Base**. Only if Dense `k=2` passes the gate do we run `2× Sparse L₀` + `2× Reset-L₀` + `8× Random LNM` + full eval & Exp A/B/C.
- **OUT OF SCOPE (Explicitly Excluded):**
  - **No Clean-Gold** (already settled cleanly on Qwen2.5 in Phase D Stage 2).
  - **No GRPO** (neither Offline-GRPO nor Online-GRPO).
  - **No Tier-1 `layer_matched` random controls** by default (we keep the strictly stronger `M = 8` `layer_norm_matched` Tier-2 control, which already delivers exact two-sided Mann-Whitney `p_min = 2/45 = 0.0444 < 0.05` against `2` $L_0$ seeds).

---

## 2. End-to-End Pipeline Architecture

```text
Stage 0 (DONE): Step 0 Headroom Probe (437s vLLM BF16)
  └── Base Llama-3.1-8B: test-1319 TM=77.03%, MATH-500=43.80%, pass@2=89.03%, J/R-Lenses verified
             │
             ▼
Stage 1: Deterministic Data Preparation (~6 min total; 0s Gold + ~5.5 min vLLM k=2 rollouts)
  ├── Deterministic split of pinned GSM8K train (7,473) -> 7,000 train / 473 val (seed=2026, SHA-256 locked)
  ├── Tokenize Gold train-7000 & val-473 (single BOS, single <|eot_id|>, completion-only labels)
  └── Generate k=2 rollouts (vLLM BF16, T=0.7) on train-7000 & val-473 -> True-Math first-correct filter
      (~6,230 k=2 train / ~421 k=2 val targets; archived to /workspace + HF)
             │
             ▼
═══════════════════════════════════════════════════════════════════════════════
TRACK 1 — GOLD SFT (UNCONDITIONAL FULL SUITE)
═══════════════════════════════════════════════════════════════════════════════
Stage 2A: Dense Gold LoRA (rank=1, all 7 projs, BF16 trunk + FP32 LoRA, 2 ep, B_eff=16 -> 875 steps)
  └── Measures exact val473 ΔCE_dense(gold) -> calibrates λ_gold + vLLM test-1319 & MATH-500 eval
             │
             ▼
Stage 2B: Sparse L0 Gold Discovery (2 seeds: s42, s43; FastRewireMLP rank=1, BF16 trunk + FP32 reads/masks)
  ├── 1,024 steps (B_eff=16 -> 2.34 ep of 7,000), freeze at 960, polish 961..1024
  ├── Run s42 first -> check 6 <= nz <= 50 & val473 rec >= 80% (single 0.5x/2x λ rule if out of band)
  ├── Export frozen binary RewireMLP -> algebraically exact Rank-1 PEFT LoRA (gate_proj + up_proj)
  └── Parity Gate (150 Qs): PyTorch BF16 FastRewireMLP vs vLLM BF16 LoRA (once on s42 + dense_gold)
             │
             ▼
Stage 2C: Matched Gold Controls (10 runs: 2× Arm B Reset-L0 + 8× Arm C Random LNM)
  ├── Identical 1,024 steps, B_eff=16, read_lr=3e-3, full_order, λ=0, z_j=1 frozen, final ckpt only
  ├── Random LNM (m0..m7): matches layer counts + down_proj norm (±10%), excludes s42 ∪ s43
  └── Timing Gate after Reset-L0 s42 -> writes timing_projection.json
             │
             ▼
Stage 2D: Gold Full Eval & Analysis (1 persistent vLLM engine + 1 PyTorch CE/Lens pass + CPU Exp A/B/C)
  ├── vLLM BF16 LoRA eval on all 13 Gold models + Base: test-1319 (13×66s ≈ 15m) + MATH-500 (13×66s ≈ 15m)
  ├── val473 Per-Token CE Decomposition (3 coarse + 6 fine + post_equals_digit + 1st-vs-2nd <<)
  ├── CPU Exp A (flips/McNemar/lengths), Exp B (4-axis subgroups + BH-FDR + OLS), Exp C (9 fidelity metrics)
  └── Neuronpedia J-Lens & R-Lens decoding (18 probes, 1,000-draw null, O(S,R), C(R←S), write-space SVD)
             │
             ▼
═══════════════════════════════════════════════════════════════════════════════
TRACK 2 — SAMPLING-SFT k=2 (GATED ON DENSE k=2 > BASE)
═══════════════════════════════════════════════════════════════════════════════
Stage 3A: Dense k=2 LoRA + Go/No-Go Gate (~12 min total)
  ├── Train Dense k=2 LoRA (rank=1, all 7 projs, 2 ep on ~6,230 targets, B_eff=16 -> ~778 steps)
  ├── Evaluate on full test-1319 (+ MATH-500) via vLLM BF16 (2.2 min)
  └── GATE CHECK vs Untuned Base (TM = 77.03%):
        • AUTO-GO:    Δ_TM >= +1.0 pp  OR  (Δ_TM > 0 AND 1-sided McNemar p < 0.05)
        • BORDERLINE: 0 < Δ_TM < +1.0 pp AND p >= 0.05  -> pause for human review
        • NO-GO:      Δ_TM <= 0                         -> STOP Track 2, archive Dense k=2 Exp A/B/C
             │ (ONLY IF GO)
             ▼
Stage 3B–3D: Symmetric Sparse k=2 (s42, s43) + Controls (2 Reset-L0 + 8 Random LNM) + Full Eval & Exp A/B/C
```

---

## 3. Fast Stack Design: BF16 Trunk + FP32 Master Trainables + Exact vLLM LoRA Export

### 3.1 Why `BF16` + `vLLM` Works Cleanly on `Llama-3.1-8B` (Zero Sealed-Code Mutation)
Phases A–D ran strict IEEE FP32 + eager attention on `Qwen2.5-1.5B` solely to preserve bit-parity with November's `pilot-2` reference — making a single `test-1319` eval take ~18 minutes (`~7 hrs` for 23 models). Phase E starts a fresh cross-family baseline where:
1. **Sealed Phase A–C modules stay 100% untouched** (`rewire_module.py`, `sft.py`, `sparse_rewiring_plan.py`). Phase E introduces a clean `FastRewireMLP` inside `pilot_eval/phase_e_common.py`.
2. **Mixed-precision discipline (`BF16` frozen trunk + `FP32` trainable master parameters):**
   - Frozen Llama-3.1-8B weights live in `torch.bfloat16` (~16 GB VRAM) with PyTorch SDPA (`attn_implementation="sdpa"`) and non-reentrant gradient checkpointing.
   - All trainable parameters — `rewire_A_{gate,up}`, `rewire_B_{gate,up}`, `rewire_log_alpha` (and Dense LoRA `lora_A`, `lora_B`) — live strictly in **`torch.float32`**! This prevents BF16 mantissa underflow in Adam updates (`lr = 1e-4 / 3e-3`) and in Hard-Concrete tail gradients (`log_alpha ≈ -10`, `P(z > 0) ≈ 1e-4`).
   - Inside `FastRewireMLP.pre_activations(x)`: base projections run in fast BF16 Tensor Cores (`self.gate_proj(x)`, `self.up_proj(x)`), while the sparse read branch computes `z * ((x.float() @ A.T) @ B.T)` in `float32` and casts the tiny delta back to `bfloat16` before addition.
3. **Algebraically Exact `RewireMLP → Rank-1 PEFT LoRA` Export for vLLM:**
   After binary hardening ($z \in \{0, 1\}^{14336}$), `RewireMLP` computes:
   $$\text{gate}(x) = W_{\text{gate}} x + \underbrace{\bigl((z[:, \text{None}] \odot B_g)\, A_g\bigr)}_{\Delta W_{\text{gate}}\text{ (rank-1)}} x, \qquad \text{up}(x) = W_{\text{up}} x + \underbrace{\bigl((z[:, \text{None}] \odot B_u)\, A_u\bigr)}_{\Delta W_{\text{up}}\text{ (rank-1)}} x.$$
   Saving $A'_p = A_p \in \mathbb{R}^{1 \times 4096}$ and $B'_p = z[:, \text{None}] \odot B_p \in \mathbb{R}^{14336 \times 1}$ (`p ∈ {gate, up}`) as a standard PEFT Rank-1 LoRA (`r = 1`, `lora_alpha = 1`, `target_modules = ["gate_proj", "up_proj"]`) is **algebraically identical** to the frozen binary `RewireMLP`!
   - A single persistent vLLM engine (`enable_lora=True`, `max_lora_rank=1`) evaluates **all 13 models per track back-to-back without reloading the 16 GB base model**, taking **`~66s`/model** on `test-1319` (`16×` faster than PyTorch eager!) and **`~66s`/model** on `MATH-500`.
   - **Verified by two independent gates:** (a) CPU unit test proving exact logit parity (`max|Δ| < 1e-5` FP32, `< 1e-2` BF16), and (b) GPU 150-question PyTorch-vs-vLLM BF16 parity check on `dense_gold` and `gold_sparse_s42` before trusting vLLM sweeps.

---

## 4. First-Principles Hyperparameter & Statistical Calibration

### 4.1 Scaling From `Qwen2.5-1.5B` (`512` Train) to `Llama-3.1-8B` (`7,000` Train)

| Parameter | Qwen2.5-1.5B (Phase D) | Llama-3.1-8B (Phase E) | Rationale |
|---|---|---|---|
| Train / Val / Test | `512` / `128` / `1,319` | **`7,000` / `473` / `1,319`** (+ `500` OOD) | Full GSM8K eliminates `512`-sample variance & gives `3.7×` larger `val473` |
| Effective Batch `B_eff` | `8` (`mb=1 × ga=8`) | **`16`** (`mb=4 × ga=4`) | `2×` cleaner per-step gradients; fits `4` examples/mask in 1 microbatch |
| Dense LoRA Budget | `64` steps (`1` ep), `LR=1e-4` const | **`2` epochs** (`875` Gold / `~778` `k=2`), `LR=1e-4`, `20`-step warmup + cosine to `1e-5` | Rank-1 (`2.62M` params) on `7,000` examples cannot overfit in 2 ep; logs `val473` every `0.5` ep |
| Sparse $L_0$ Steps / Freeze | `1,024` steps, freeze `960`, `16` ep | **`1,024` steps, freeze `960`** (`2.34` ep of `7,000`) | Preserves exact Hard-Concrete drain (`med_la: +1.0 → ~−10.0`) while seeing every train row `2.34×` |
| `read_lr` / `mask_lr` | `3.0e-3` / `0.10`, warmup `20` | **`3.0e-3` / `0.10`, warmup `32`** | Same Adam per-step magnitude; longer warmup stabilizes `d=4096` early steps |
| $L_0$ Penalty $\lambda$ | `6e-4 · (ΔCE / 0.1777)` | **`6e-4 · (ΔCE_dense / 0.1777)`** (+ 1-step `s42` band rule `6 ≤ nz ≤ 50`) | `expected_active` is a *sum*, so marginal cost per neuron is $\lambda$, scaling with $\Delta\text{CE}_{\text{dense}}$ |
| Controls (Arm B + Arm C) | `2` Reset-L₀ + `8` LNM (`1,024` steps) | **`2` Reset-L₀ + `8` LNM (`1,024` steps, `B_eff=16`, final ckpt)** | Zero `val473` peeking, identical data order & budget; exact 2-sided MWU `p_min = 2/45 = 0.0444 < 0.05` |

### 4.2 Why `6 ≤ nz ≤ 50` Calibration Rule Has Zero Test Leakage
On an untested `8B` family (`458,752` neurons), the headroom-scaled $\lambda_{\text{init}}$ is our best principled prior, not a guarantee that `nz` lands in `[6, 50]`. Therefore:
- Run `s42` first at $\lambda_{\text{init}}$. Inspect ONLY `nz` at `step = 960` and `val473` CE recovery (never `test-1319`!).
- If `6 ≤ nz ≤ 50` and `val473 CE rec ≥ 80%`, lock $\lambda = \lambda_{\text{init}}$ for `s43`.
- If `nz < 6` (or `rec < 75%`), halve $\lambda \leftarrow 0.5\,\lambda_{\text{init}}$ once; if `nz > 50`, double $\lambda \leftarrow 2.0\,\lambda_{\text{init}}$ once; rerun `s42` and lock that single adjusted $\lambda$ for `s43`. Both attempts are logged in `lambda_calibration.json`.

### 4.3 Three-Arm Control Logic & Statistical Power
Exactly mirroring Phase D Stage 3:
- **Arm A (Joint Discovery $L_0$, `s42` & `s43`):** Jointly discovers & trains sparse neurons.
- **Arm B (`Reset-L₀`, `s42` & `s43`):** Freezes the exact discovered survivor IDs (`z_j = 1`, `λ = 0`), resets `A ~ N(0,1)/√d, B = 0`, and trains under the exact Arm C recipe. **A vs B** isolates optimization history; **B vs C** isolates pure neuron identity.
- **Arm C (`Random LNM`, `M = 8` draws `m0..m7`):** Matches the exact per-layer neuron histogram of the reference $L_0$ seed (`s42` by default) and matches each neuron's `down_proj` column norm within `±10%` (widening to `±15%` only if `<20` candidates exist), strictly excluding `survivors(s42) ∪ survivors(s43)`.
- **Exact Non-Parametric Power:** `2` vs `8` yields exact one-sided Mann-Whitney `p_min = 1/45 = 0.0222` and two-sided `p_min = 2/45 = 0.0444 < 0.05` on every model-level metric (`val473` CE recovery, `test-1319` accuracy, and all 9 Exp C teacher-fidelity metrics). Never use pooled question-level `paired_t` to claim neuron-level significance (per Phase D review lesson).

---

## 5. Lessons Built In as Hard Guardrails

Every major failure from Phases A–D (`docs/agents/experiment-lessons.md`) and Step 0 is prevented by design:
1. **Llama-3 double-BOS & `<|eot_id|>` supervision guard:** Always tokenize rendered chat strings with `add_special_tokens=False`; assert `tokens[0] == 128000`, `tokens[1] != 128000`, `tokens[-1] == 128009`, exact prefix match, and `prompt_template_sha256` lock against Step 0 (`66f59551...`).
2. **Clean container & NVMe cache discipline:** Use a matched `vllm` container (avoiding Step 0's `torch._inductor` `deep_gemm` mismatch and Debian `PyJWT` uninstall error); keep `HF_HOME=/root/.hf_cache`, `PIP_CACHE_DIR=/root/.pip_cache`, `HF_HUB_ENABLE_HF_TRANSFER=0`, repo/models/lenses on `/root/`; mirror bytes to `/workspace` with `shutil.copyfile` (never `copy2`/`utime`).
3. **Never auto-stop Pods by default** (`NO_STOP=1` default).
4. **Content-addressed resume (`identity_sha256`):** Bind every output (`config.json`, `summary.json`, `complete.json`) to model rev, dataset SHA-256, checkpoint SHA-256, and hyperparameters; unlink `complete.json` before re-running; never mark failed/aborted runs complete (Phase D `P1-1` fix).
5. **Dual scorer with Llama-3 tolerance:** Always score both `True-Math` and `flexible-v3`; log every `v3_ok_tm_miss` item ID (`assert v3_ok_tm_miss <= 5` on `test-1319`, matching Step 0's `2/1319` baseline).
6. **Neuronpedia `J/R-Lens` orientation & L31 boundary check:** Verify `J[l]` covers `l = 0..30` with `I_4096` for `l = 31`, and assert `J` matrix-vector orientation (`J @ v` vs `J.T @ v`) explicitly against `lm_head` before decoding.

---

## 6. Compute & Cost Budget (First-Principles FLOP Estimate)

With `B_eff = 16` (`~4,000` tokens/step) × `1,024` steps ≈ `2.6e17` FLOPs/run in BF16 + SDPA + grad-ckpt, and vLLM BF16 measured empirically at `66s` per `test-1319` and `66s` per `MATH-500`:

| Stage | Work Units | 1× H100-80GB SXM (~`$2.80/hr`) | 1× A100-80GB SXM (~`$1.80/hr`) |
|---|---|---|---|
| **Stage 1: Data Prep + `k=2` Rollouts** | `7,473 × 2` vLLM rollouts + tokenization | ~6 min (`$0.30`) | ~8 min (`$0.25`) |
| **Track 1 — Dense Gold + Parity Gate** | 1× 875-step LoRA + 150-Q parity + vLLM eval | ~15 min (`$0.70`) | ~28 min (`$0.85`) |
| **Track 1 — Sparse $L_0$ Gold (`s42`, `s43`)** | 2× 1,024-step runs (+ optional 1× λ recal) | ~26 min (`$1.20`) | ~55 min (`$1.65`) |
| **Track 1 — Controls (`2 Reset-L₀ + 8 LNM`)** | 10× 1,024-step frozen-mask runs | ~2.1 hrs (`$5.90`) | ~4.5 hrs (`$8.10`) |
| **Track 1 — Full Eval + CE Decomp + Lenses** | 13× (`test-1319` + `MATH-500`) + `val473` CE + Lenses | ~38 min (`$1.80`) | ~48 min (`$1.45`) |
| **TRACK 1 (GOLD) SUBTOTAL** | **13 trained models + Base, full GSM8K + OOD** | **~3.5 hrs (`~$9.90`)** | **~6.6 hrs (`~$12.30`)** |
| **Track 2 — Dense `k=2` + Go/No-Go Gate** | 1× ~778-step LoRA + `test-1319` & `MATH-500` | ~12 min (`$0.55`) | ~22 min (`$0.65`) |
| **Track 2 — Full Sparse + Controls (ONLY IF GO)** | 2× Sparse + 10× Controls + 13× full eval + Lenses | ~3.2 hrs (`$9.00`) | ~6.0 hrs (`$10.80`) |
| **FULL PHASE E TOTAL (if Track 2 = GO)** | **26 trained models + Base** | **~6.9 hrs (`~$19.50`)** | **~13.0 hrs (`~$23.75`)** |

*All estimates are verified automatically on the target GPU via `timing_projection.json` right after Dense Gold and Reset-L₀ `s42`.*

---

## 7. Four-Regime Sparse Extension & Unified 4-Factor Measurement Design (Updated 2026-12-24)

Following the verified single-BOS Scout, Gold Sparse (`s42` `7n`, `s43` `5n`), and Hard-Filtered RFT (`G=8`, P1-2 phrasing audit) runs on `Llama-3.1-8B-Instruct`, Phase E expands from a 2-track comparison into a **4-regime study of how post-training supervision structure shapes sparse neuronal recruitment** (`Gold SFT` · `Sampling-SFT k=2` · `Hard-Filtered RFT` · `OPSD`).

**Immediate execution focus:** **Train the remaining sparse seeds first** (`Hard-RFT` `s42/s43`, `k=2` `s42/s43`, then `OPSD`), keeping matched random controls, `B1` token-stream activations, and `B2` surgical causal ablations cleanly queued for the later analysis phase.

### 7.1 Current Status Matrix Across All 4 Regimes (`Llama-3.1-8B-Instruct`)

| Stage / Deliverable | 1. Gold SFT (`7,000` train) | 2. Sampling `k=2` (`~6,216` train) | 3. Hard-RFT (`G=8`, `2,182` train) | 4. OPSD (Privileged-Context) |
|---|:---:|:---:|:---:|:---:|
| **Data Prep & Verification** | **DONE** (`val473`) | **DONE** (`k=2` rollouts) | **DONE** (`56k` `.jsonl.gz` + P1-2 audit) | **PLANNED** (clean `\boxed{}`) |
| **Dense `r=1` Teacher** | **DONE** (`ΔCE=0.8338`, TM `73.6%`, M500 `32.8%`) | **DONE** (`ΔCE=0.0157`, TM `78.7%`, M500 `46.8%`) | **DONE** (`ΔCE=0.0196`, TM `79.8%` raw / `+0.15pp` ex-phrasing, M500 `45.2%`) | **PLANNED** (Wave 5) |
| **Sparse $L_0$ Seeds (`s42`, `s43`)** | **DONE** (`s42` `7n` `89.0%` CE, `s43` `5n` `89.2%` CE, Parity Gate PASS) | **DONE** (`s42` `9n`, `s43` `13n`, `98%` CE, `85%` `R_KL`) | **DONE** (`s42` `11n`, `s43` `8n`, `95.7%` CE, `75%` val `R_KL`) | **PLANNED** (Wave 5) |
| **vLLM `test-1319` + `MATH-500` + Exp A/B** | **DONE** (Base, Dense, `s42`, `s43`) | **DONE** (Dense, `s42`, `s43`) | **DONE** (Dense, `s42`, `s43`) | **PLANNED** (Wave 5) |
| **CE Decomp + $\mathrm{PR}_{\text{token}}$ + Dense KL ($R_{\text{KL}}$)** | **DONE** | **DONE** | **DONE** | **PLANNED** (Wave 5) |
| **Neuronpedia `J/R-Lens` + Subspace Audit** | **DONE** (`O_R=0.064, p=0.379`) | **DONE** (`O_R=0.783, p=0.001`) | **DONE** (`O_R=0.763, p=0.001`) | **PLANNED** (Wave 5) |
| **Matched Controls (`2 Reset-L₀ + 8 Random LNM`)** | **CODE READY (`wave4_gold_controls`)** | **CODE READY (`wave4_k2_controls`)** | **CODE READY (`wave4_hard_rft_controls`)** | **PLANNED** (Wave 5, registry ready) |
| **`B1` Token-Stream Activations & `B2` Causal Ablations** | **CODE READY (`wave3_causal --regime gold`)** | **CODE READY (`wave3_causal --regime k2`)** | **CODE READY (`wave3_causal --regime hard_rft`)** | **PLANNED** (Wave 5, dynamic fallback) |

---

### 7.2 Stage P1 — Sparse Seed Training Focus (Small-Gap Hard-Concrete Guardrails)

Because `k=2` (`ΔCE = 0.0157`) and `Hard-RFT` (`ΔCE = 0.0196`) have `42×–53×` smaller global `ΔCE` than Gold (`0.8338`), `scripts/run_phase_e_train_sparse.py` will add lightweight diagnostic instrumentation before running `Hard-RFT s42` and `k=2 s42` (no algorithm replacement unless diagnostics fail):

1. **Full Pre-/Post-Freeze CE Trajectory (fixes stochastic-background blind spot):**
   - Measure `val_ce_stochastic` (Monte Carlo sampled gates right before `step = 960`) → `val_ce_soft` (deterministic continuous gate) → `val_ce_hard` (binary `+20/−20` hardened mask) → `val_ce_final` (after 64 consolidation steps `961..1024`).
   - Compute **normalized freeze drift**:
     $$D_{\text{freeze}}^{\text{raw}} = \frac{\mathrm{CE}_{\text{hard}} - \mathrm{CE}_{\text{stoch}}}{\Delta\mathrm{CE}_{\text{dense}}}, \qquad D_{\text{freeze}}^{\text{post}} = \frac{\mathrm{CE}_{\text{final}} - \mathrm{CE}_{\text{stoch}}}{\Delta\mathrm{CE}_{\text{dense}}}$$
     Operational tolerances: `< 2%` excellent, `2–5%` acceptable, `5–10%` investigate, `≥ 10%` `high_background_drift` (plus `collapsed_zero_neurons` if `nz=0` and `poor_recovery` if `rec < 50%` — all three halt before `s43`). Small-gap Wave 2 runs (`k2`, `hard_rft`) use a **post-freeze-only** consolidation LR floor (`--consolidation-lr-ratio 0.10`) so discovery (`steps 1..960`) uses the exact same LR schedule as Gold.
2. **Background & Gate-Gradient Instrumentation:**
   - Log `background_exp_active = sum_{i not in S_hard} P(m_i > 0)`, tail quantiles (`p90_la`, `p99_la`, `p999_la`), and competing gate-gradient norm ratio $\rho = \|\nabla_\alpha L_{\text{task}}\|_2 / (\|\lambda \nabla_\alpha R_{L_0}\|_2 + \epsilon)$ on candidate vs. background gates.
3. **Contingency Knob (Only If Needed):**
   - Run `s42` first with auto-scaled $\lambda_{\text{init}}$. If `s42` shows high normalized drift (`D_freeze > 10%`) or `nz = 0` even after consolidation, enable optional **Constrained Hard-Concrete** (`--target-k`, dual update $\lambda_{t+1} = \max(0, \lambda_t + \eta_\lambda(\text{exp\_active} - K_{\text{target}}))$).

---

### 7.3 Stage P2 — Unified 4-Factor Mechanistic Measurement Suite (Zero New Training)

Grounded directly in the SwiGLU Rank-1 chain-rule decomposition for neuron $(l, i)$’s recruitment pull:
$$-\frac{\partial \ell_t}{\partial b_{g,i}} = \underbrace{\Big\langle e_{y_t} - p_0,\; J_{l \to \text{logits}}(t)\,w_i \Big\rangle}_{\text{Factor 1: Token target } \times \text{ Write direction}} \;\times\; \underbrace{\operatorname{SiLU}'(r_i)\,(u_i \cdot h_t)}_{\text{Factor 2: Pretrained excitability}} \;\times\; \underbrace{\big(a_{l,g} \cdot h_t\big)}_{\text{Factor 3: Learned read sensor}}$$

Every surviving neuron across all 4 sparse models is profiled uniformly along four measurements:

1. **Factor 1a — Extended Per-Token CE Decomposition & $\mathrm{PR}_{\text{token}}$:**
   - **Position bins:** 10 normalized deciles (`0–10% ... 90–100%`) plus `final 16 tokens` and `final 32 tokens`.
   - **Token categories (10 disjoint roles):** `intro_prose`, `intermediate_prose`, `arithmetic_ops`, `intermediate_digits`, `delimiters`, `conclusion_markers`, `final_answer_number`, `post_answer_trailing_numbers`, `post_answer_prose`, and `<|eot_id|>` — reporting both within-bucket intensity $\mu_c$ and additive share $A_c = p_c \mu_c$.
   - **Cancellation & concentration:** Separate $\Delta\mathrm{CE}^+$ and $\Delta\mathrm{CE}^-$ (cancellation ratio $\gamma_{\text{cancel}} = \Delta\mathrm{CE}^- / \Delta\mathrm{CE}^+$), top-1%/5%/10% positive token share, and normalized token participation ratio $f_{\text{tok}} = \mathrm{PR}_{\text{token}} / N$.
2. **Common Functional Ruler — Dense-to-Sparse Forward-KL Recovery ($R_{\text{KL}}$):**
   - Evaluate $R_{\text{KL}} = 1 - \mathbb{E}[D_{\text{KL}}(\pi_D \| \pi_S)] / \mathbb{E}[D_{\text{KL}}(\pi_D \| \pi_0)]$ (reporting raw numerator, raw denominator, and question-level bootstrap CIs) on shared held-out prefix banks (`GSM8K val`, `GSM8K base rollouts`, and `MATH-500`).
   - Standardizes all 4 regimes onto one metric and directly explains `Gold s42 (7n)` vs. `s43 (5n)` divergence on `MATH-500` (`31.8%` vs. `43.6%`).
3. **Factor 1b — Lens Readouts & Late-Hub vs. Mid-Router Classification (`J-Lens`, `R-Lens`, `Logit-Lens`):**
   - Official Neuronpedia `J-Lens` & `R-Lens` top promoted/suppressed tokens, 18-probe alignment, 1,000-draw real-neuron null, `O(S, R)`, `C(R ← S)`, and top-5 write-space SVD.
   - **Direct-vs-Transported ratio:** $\cos(W_U w_i,\; W_U J_{l \to \text{logits}} w_i)$ + survivor layer depth $l$ to distinguish **late literal-word hubs** (`L26–L31`, e.g., Gold delimiters / Hard-RFT closing suppression) from **mid-layer attention-routing circuits** (`L8–L20`).
4. **Factor 3 — Learned Read-Vector Sensor Analysis ($a_{l,g}, a_{l,u}$ — New):**
   - Project validation residual streams onto unit read vectors: $\phi_{l,g}(t) = \hat{a}_{l,g}^\top h_{l,t}$ (and $\phi_{l,u}(t)$).
   - Report top-10 highest-$\phi(t)$ triggering token contexts, position-bin selectivity profile of $\phi(t)$, sensor sharpness (top-1% peak / kurtosis), and effective row-update norms $\|b_{g,i} a_{l,g}\|_2 + \|b_{u,i} a_{l,u}\|_2$.

---

### 7.4 Waves 3 & 4 — Controls, Activations & Surgical Causal Ablations (Implemented, CPU-Tested)

1. **Wave 4 — Direct Matched Controls (`wave4_gold_controls`, `wave4_hard_rft_controls`, `wave4_k2_controls`):**
   - Powered by a centralized `PHASE_E_REGIME_SPECS` registry in `pilot_eval/phase_e_common.py` covering `gold`, `k2`, `hard_rft`, and future `opsd` / `opd` with zero edits to training/eval/analysis scripts.
   - Fresh-pod safe: `run_phase_e_train_controls.py` restores `dense_{regime}`, `sparse_{regime}_s{42,43}`, and regime train/val JSONLs; `run_phase_e_vllm_eval.py` restores missing control LoRA exports before verifying `expected_n_random=8`.
   - `scripts/analyze_test1319_behavior.py` dynamically computes Exp C fidelity + exact Mann-Whitney U tests across every `dense_<regime>` present (including `hard_rft`, `opsd`, `opd`).
2. **Wave 3 — `B1` Activation Shifts & `B2` Surgical Causal Ablations (`scripts/run_phase_e_causal_ablation.py`, `--track wave3_causal`):**
   - **B1 (`Δa` & `‖Δa · w_i‖`):** Measures paired base-vs-rewired shifts on `regime_val`, `gsm8k_base_rollout`, and `math500_base_rollout` prefixes (preserving `gold` and MATH-500 `\boxed{...}` span roles, hashing `lens_subspace_audit.json` into unit identity, failing loudly on missing rollouts), resolving pretrained `J/R-Lens` `signed_z` directions into effective `promotes`/`suppresses` (or `mixed_net_*` when `sign_coherence < 0.5`) alongside unsigned magnitudes, 10-role and decile profiles, and top-5 +/- contexts. Note: `Δa` includes upstream layer edits and is treated as a hypothesis for B2.
   - **B2 (Exact Row-Zeroed Rank-1 LoRAs + Single-BOS vLLM):** Zeroes targeted `(layer, idx)` rows in `lora_B` (`gate_proj` + `up_proj`) without modifying base weights or `lora_A`, validating curated groups strictly against survivor sets (zero silent shrinkage) and evaluating full `test-1319` + `MATH-500` (with blank-line-invariant `gold_in_final_sentence` phrasing audit, blank-line counts, paired vs-unablated & vs-base McNemar p-values, and BH-FDR `q`-values):
     - **Gold `s42` (7n):** `L26 #2189` (`=`), `L20 #2269` (`**`), pair, `L6` `\n` (`#3810`, `#9093`), all 4 OOD suspects, and the other 3 non-suspects (testing MATH-500 rescue from `31.8%` / `153` caps).
     - **Gold `s43` (5n):** `L27 #9267` (`####`), `L31 #8881` (`digits 0–9`), pair, and the remaining 3 early/mid neurons.
     - **Hard-RFT (`s42` 11n / `s43` 8n):** Hard-RFT-unique `L30 #1457` (`\n +6.1σ`) vs the 5 shared `L27–L29` core neurons (and non-core complements), tracking `gold_in_final_para` phrasing deltas.
     - **`k=2` (`s42` 9n / `s43` 13n):** Shared 5 core `L27–L29` neurons vs non-core neurons (plus `L27 #5147` and `L29` core 4).
     - **Future `opsd` / `opd`:** Automatic shared/unique, late-vs-early/mid, and top-4 read-norm LOO groups (plus `--plan-mode loo|preset+loo`, `--ablate`, and `--ablation-spec-json`).

