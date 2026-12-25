# Phase E Technical Specification — Llama-3.1-8B-Instruct Full-GSM8K Sparse Rewiring (Gold + Gated `k=2`)

**Date:** 2026-12-23  
**Companion Design Doc:** [DESIGN.md](./DESIGN.md)  
**Branch:** `sparse-rewiring/phase-e`  
**Output Root (RunPod Volume):** `/workspace/neuron-audit/c-attribution/phase-e/`  
**HF Backup Repo:** `Prasadmahadik/spar-sparse-rewiring-artifacts` (prefix `phase-e/`)  
**Local NVMe Work Root:** `/root/phase-e-work/` (never put caches or clones on `/workspace`)

---

## 1. Pinned Inputs, Prompt Template & Split Locks

Every script MUST verify these exact pins before starting work and record them in every `config.json`:

| Asset | Repo / Source | Exact Pinned Revision / Identity |
|---|---|---|
| Base Model | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` (`32` layers, `d=4096`, `n=14336`, `N=458,752`) |
| GSM8K Dataset | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` (`main/train-00000-of-00001.parquet` `7,473` rows, `main/test-00000-of-00001.parquet` `1,319` rows) |
| MATH-500 OOD | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` (`test.jsonl`, `500` rows) |
| Neuronpedia J-Lens | `neuronpedia/jacobian-lens` | `llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt` (`31 × [4096, 4096]` FP16) |
| Neuronpedia R-Lens | `neuronpedia/jacobian-lens` | `llama3.1-8b-it/rlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_rlens.pt` (`31 × [4096, 4096]` FP16) |
| Prompt Template | `render_chat_prompt` (`run_phase_e_headroom_probe.py`) | `system="You are a helpful assistant."`, `user="Solve this math problem step by step.\n\n{question}"`, `prompt_template_sha256 == "66f595512096d413f9dca7a049e1e43fd7e39cd0bf7252159df43f0f6a2d5c31"` |
| Special Token IDs | Llama-3.1 tokenizer | `bos_token_id = 128000`, `eot_token_id = 128009`, `stop_token_ids = [128001, 128009]` |
| Step 0 Base Anchor | `headroom_probe_summary.json` | `test-1319 TM = 0.770281` (`1016/1319`), `v3 = 0.733131`, `len = 241.8`, `MATH-500 = 0.4380` (`219/500`) |

### 1.1 Deterministic `7,000 / 473` Train/Val Split Contract
- Take all `7,473` rows of pinned `openai/gsm8k` `train` split (`index = 0..7472`).
- Shuffle indices with `random.Random(2026).shuffle(indices)`.
- **`train_indices = sorted(indices[:7000])`** (`7,000` rows), **`val_indices = sorted(indices[7000:])`** (`473` rows).
- **Hard assertions:**
  - `len(train_indices) == 7000`, `len(val_indices) == 473`, `set(train_indices).isdisjoint(val_indices)`.
  - Zero normalized question-text overlap between `train ∪ val` and `test-1319`.
  - Persist `split_manifest.json` containing `train_indices`, `val_indices`, and SHA-256 digests of the serialized train/val/test JSONLs.

### 1.2 Llama-3.1 Tokenization & Completion-Only Supervision Contract
For every training/validation item `(question, target_text)`:
1. Render `prompt = render_chat_prompt(tok, GSM8K_USER_TEMPLATE.format(question=question))`.
2. Render `full = tok.apply_chat_template([{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": ...}, {"role": "assistant", "content": target_text}], tokenize=False, add_generation_prompt=False)`.
3. Encode BOTH with **`add_special_tokens=False`** (MANDATORY: `apply_chat_template` already prepends `<|begin_of_text|>`).
4. **Hard assertions on 100% of items (zero silent drops):**
   - `tokens[0] == 128000` and `tokens[1] != 128000` (forbids double BOS!).
   - `tokens[:len(prefix)] == prefix` (exact prompt/completion boundary!).
   - `tokens[-1] == 128009` (`<|eot_id|>`) and `tokens[len(prefix):].count(128009) == 1`.
   - `labels == [-100] * len(prefix) + tokens[len(prefix):]` (completion-only loss, including the single supervised `<|eot_id|>`).
   - `len(tokens) <= 2048` (no truncation allowed; assert `max_len <= 2048`).

---

## 2. Module & Script Layout (`spar-pilot`)

All sealed Phase A–C modules (`rewire_module.py`, `sft.py`, `sparse_rewiring_plan.py`) remain **100% unmodified**. Phase E adds:

| File | Responsibility |
|---|---|
| `pilot_eval/phase_e_common.py` | `FastRewireMLP` (BF16 base + FP32 `rewire_A/B/log_alpha`), `export_rewire_to_peft_lora`, dynamic right-padded collator, `SharedMaskCache` for microbatches, deterministic `full_order` builder, `identity_sha256` content-addressed resume helpers, Neuronpedia `J/R-Lens` loader + orientation verifier + `O(S,R)` / `C(R←S)` / SVD math, safe `/workspace` byte-copy (`shutil.copyfile`). |
| `scripts/run_phase_e_prepare_data.py` | Stage 1: Builds locked `7,000/473` split, tokenizes Gold train/val, generates `k=2` vLLM BF16 rollouts (`T=0.7`, `top_p=0.95`, `seed=2026`, `max_new_tokens=1024`) on all `7,473` rows, applies `True-Math` first-correct filter, saves `gold_{train,val}.jsonl` and `k2_{train,val}.jsonl` + `data_manifest.json`. |
| `scripts/run_phase_e_train_dense.py` | Stages 2A & 3A: Trains Rank-1 Dense LoRA (`gold` or `k2`) in BF16 trunk + FP32 LoRA with SDPA & grad-ckpt; evaluates `val473` CE every `0.5` epochs; saves PEFT adapter + `config.json` + `steps.jsonl` + `val_ce_curve.json` + `complete.json`. |
| `scripts/run_phase_e_train_sparse.py` | Stages 2B & 3B: Trains Sparse $L_0$ `FastRewireMLP` (`s42`, `s43`) with headroom-scaled $\lambda$ + `s42` band-check rule (`6 ≤ nz ≤ 50`), freeze at `step=960` (`hardening.json`), polish `961..1024`, exports algebraically exact Rank-1 PEFT LoRA (`lora_export/`), saves `rewire_state.safetensors`, `survivors.json`, `steps.jsonl`, `config.json`, `complete.json`. |
| `scripts/run_phase_e_train_controls.py` | Stages 2C & 3C: Trains `2× Arm B Reset-L₀` (`s42`, `s43`) + `8× Arm C Random LNM` (`m0..m7`) with frozen binary masks (`λ=0`, `z_j=1`), writes `timing_projection.json` after Reset-L₀ `s42`, exports each checkpoint's exact Rank-1 PEFT LoRA (`lora_export/`). |
| `scripts/run_phase_e_vllm_eval.py` | Stages 2D, 3A-gate & 3D: Runs a single persistent vLLM BF16 engine (`enable_lora=True`, `max_lora_rank=1`) across `base`, `dense`, `sparse_l0`, `reset_l0`, and `random_lnm` on `test-1319` + `MATH-500`, runs the 150-Q PyTorch-vs-vLLM parity gate, and enforces Track 2's Go/No-Go gate (`track2_gate.json`). |
| `scripts/run_phase_e_analyze.py` | Stages 2D & 3D Analysis: (1) `val473` Per-Token CE Decomposition (3 coarse + 6 fine + `post_equals_digit` + 1st-vs-2nd `<<`), (2) CPU Exp A/B/C via `analyze_test1319_behavior.py` + `MATH-500` L1–L5 breakdown, (3) Neuronpedia `J/R-Lens` 18-probe decoding, 1,000-draw real-neuron null, `O(S,R)` / `C(R←S)` energy coverage, and write-space SVD. |
| `scripts/run_phase_e_track.sh` | Clean operator shell driver (`NO_STOP=1` default, `--track gold|k2_gate|k2_full`, HF upload after each stage, zero bare `set -e` in interactive snippets). |
| `tests/test_phase_e_contracts.py` | Full CPU-only unit test suite run before touching any GPU. |

---

## 3. Mathematical & Implementation Contracts

### 3.1 `FastRewireMLP` (BF16 Frozen Trunk + FP32 Trainables)
- Wraps each Llama-3.1 `LlamaMLP` (`gate_proj`, `up_proj`, `down_proj`, `act_fn`, zero bias).
- Base weights stay frozen in `torch.bfloat16` (`requires_grad=False`).
- Trainable parameters (`dtype=torch.float32`, `requires_grad=True`):
  - `rewire_A_gate`, `rewire_A_up`: shape `[1, 4096]`, initialized from CPU `torch.Generator().manual_seed(seed + layer)` as `N(0, 1) / sqrt(4096)` (gate drawn first, then up).
  - `rewire_B_gate`, `rewire_B_up`: shape `[14336, 1]`, initialized to exact `0.0`.
  - `rewire_log_alpha`: shape `[14336]`, initialized to `1.0`.
- Forward pass:
  ```python
  gate = self.gate_proj(x)
  up = self.up_proj(x)
  if self.enabled:
      x_f32 = x.float()
      z = self.gate_values().float()  # [n]
      d_gate = z * ((x_f32 @ self.rewire_A_gate.T) @ self.rewire_B_gate.T)
      d_up   = z * ((x_f32 @ self.rewire_A_up.T)   @ self.rewire_B_up.T)
      gate = gate + d_gate.to(gate.dtype)
      up   = up   + d_up.to(up.dtype)
  return self.down_proj(self.act_fn(gate) * up)
  ```
- **Hard-Concrete constants (identical to Phases A–D):** `beta = 2/3`, `gamma = -0.1`, `zeta = 1.1`, `log_alpha_init = 1.0`, freeze rule `z_det > 0` (`log_alpha > -ln(11)` → `+20.0`, else `-20.0`).
- **Padding invariance contract:** Dynamic right-padding to longest sequence in microbatch (`microbatch = 4`, padded to multiple of 8, `attention_mask` 1 on real tokens and 0 on pad, `labels = -100` on pad). Loss per optimizer step uses **exact step-token denominator** (`sum_tokens_in_step(nll) / total_supervised_tokens_in_step`), independent of microbatch grouping.

### 3.2 Algebraically Exact `RewireMLP → Rank-1 PEFT LoRA` Export (`export_rewire_to_peft_lora`)
Given a frozen binary `FastRewireMLP` checkpoint (`log_alpha ∈ {+20, -20}`, deterministic gate $z \in \{0, 1\}^{14336}$):
- For every layer `l ∈ 0..31` and `part ∈ {gate, up}`:
  - `lora_A` key: `base_model.model.model.layers.{l}.mlp.{part}_proj.lora_A.weight` = `rewire_A_{part}` (`shape [1, 4096]`, stored in `bfloat16` or `float32` safetensors; store in **`float32`** so PEFT/vLLM casts cleanly without double rounding!).
  - `lora_B` key: `base_model.model.model.layers.{l}.mlp.{part}_proj.lora_B.weight` = `(z.unsqueeze(1) * rewire_B_{part})` (`shape [14336, 1]`, exact `0.0` on all `14,336 - k_l` inactive rows!).
- `adapter_config.json`:
  ```json
  {
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "base_model_name_or_path": "meta-llama/Llama-3.1-8B-Instruct",
    "r": 1,
    "lora_alpha": 1,
    "lora_dropout": 0.0,
    "bias": "none",
    "target_modules": ["gate_proj", "up_proj"],
    "inference_mode": true
  }
  ```
- **Hard verification contract:**
  1. `count_nonzero(lora_B) <= 2 * nz` (exact row sparsity preserved).
  2. CPU unit test on toy Llama model: `max|logits_fast_rewire - logits_peft_lora| < 1e-5` (FP32) and `< 5e-3` (BF16).
  3. **GPU PyTorch-vs-vLLM Parity Gate:** On the first `150` `test-1319` questions (`seed=0` fixed slice `0..149`), evaluate `dense_gold` and `gold_sparse_s42` with BOTH PyTorch BF16 (`FastRewireMLP` / `PeftModel`) and vLLM BF16 (`LoRARequest`). Assert `|acc_vllm - acc_pt| <= 0.015` (`1.5 pp`) and `|mean_len_vllm - mean_len_pt| <= 8.0` tokens. Log `parity_gate.json`; abort if violated!

---

## 4. Stage-by-Stage Training & Gating Specifications

### 4.1 Stage 1 — Data Prep & `k=2` Rollout Generation (`run_phase_e_prepare_data.py`)
- **Gold Targets:** Exact raw GSM8K `answer` strings for `train_indices` (`7,000`) and `val_indices` (`473`).
- **`k=2` Rollouts (vLLM BF16):**
  - `SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=1024, stop_token_ids=[128001, 128009], seed=2026)`.
  - Run on all `7,000` train prompts and `473` val prompts (`14,946` completions total; `~5.5 min` on H100/A100).
  - **First-correct deterministic filter:** Score both completions with `True-Math` (`extract_true_math_last_number`, `capped = (len_tok >= 1024)`). If completion `0` is correct and uncapped, select `0`; else if completion `1` is correct and uncapped, select `1`; else drop prompt. (Zero length cherry-picking; exact parity with Qwen2.5 `k=2`!).
  - Assert train yield `>= 5,500` (`~6,230` expected from `89.03%` `pass@2`) and val yield `>= 370` (`~421` expected).
  - Save full raw rollouts (`k2_raw_rollouts_{train,val}.jsonl`) plus tokenized supervised files (`gold_{train,val}.jsonl`, `k2_{train,val}.jsonl`) and `data_manifest.json` (with SHA-256 of every file).

### 4.2 Stages 2A & 3A — Dense LoRA (`run_phase_e_train_dense.py`)
- **Architecture:** PEFT `LoraConfig(r=1, lora_alpha=1, lora_dropout=0.0, bias="none", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])`.
- **Precision:** Base frozen `torch.bfloat16`; LoRA `A/B` trainable `torch.float32`; `attn_implementation="sdpa"`; `gradient_checkpointing=True` (`use_reentrant=False`).
- **Schedule:** `2` full epochs (`875` steps for `7,000` Gold; `floor(2 * N_k2 / 16)` ≈ `778` steps for `k=2`), `microbatch = 4`, `grad_accum = 4` (`B_eff = 16`), `AdamW(lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`, `max_grad_norm = 1.0`, linear warmup `20` steps + cosine decay to `1e-5`, deterministic epoch shuffle (`seed = 42`).
- **Validation Logging:** Evaluate `val473` (or `k2_val`) completion-only CE in FP32 logits (`logits.float()`) at epochs `0.0` (exact Base CE), `0.5`, `1.0`, `1.5`, `2.0`. Always export the **final 2-epoch adapter** (zero val-set early-stopping bias) and record `val_ce_base`, `val_ce_dense`, and `delta_ce_dense = val_ce_base - val_ce_dense`.

### 4.3 Stages 2B & 3B — Sparse $L_0$ Discovery (`run_phase_e_train_sparse.py`)
- **Seeds:** `s42` (`seed=42`, `mask_noise_seed=1042`) and `s43` (`seed=43`, `mask_noise_seed=1043`).
- **Hyperparameters:**
  - `rank = 1`, `microbatch = 4`, `grad_accum = 4` (`B_eff = 16`), `examples_per_mask = 4` (1 shared uniform noise draw per microbatch, cached across gradient-checkpointing recomputes).
  - `total_steps = 1024`, `warmup_steps = 32`, `freeze_after_step = 960` (`64` polish steps `961..1024`), cosine decay to `0.0` (`sp.lr_multiplier`).
  - `read_lr = 3.0e-3` (`AdamW`, `betas=(0.9, 0.99)`, `clip_norm=1.0`), `mask_lr = 0.10` (`AdamW`, `betas=(0.9, 0.99)`, unclipped).
  - **Initial $\lambda$:** $\lambda_{\text{init}} = 6.0 \times 10^{-4} \cdot (\Delta\text{CE}_{\text{dense}} / 0.1777)$.
  - **Pre-specified `s42` Band Check (zero `test-1319` peeking):** After `s42` finishes:
    - Target band: `6 <= nz <= 50` AND `val_ce_recovery >= 0.75`.
    - Priority order (unambiguous):
      1. If `nz > 50` AND `val_ce_recovery < 0.75`: halt as `diagnostic_stop` (too many neurons AND poor recovery indicates an optimization/LR issue; halving $\lambda$ would push `nz` even higher).
      2. Else if `nz > 50`: set `lambda = 2.0 * lambda_init` and rerun `s42` once.
      3. Else if `nz < 6` OR `val_ce_recovery < 0.75`: set `lambda = 0.5 * lambda_init` and rerun `s42` once.
      4. Else (`6 <= nz <= 50` and `val_ce_recovery >= 0.75`): accept `lambda_init`.
    - Lock the resulting `lambda_final` in `lambda_calibration.json` so both `s43` and any subsequent resume read `lambda_final` without overwriting calibrated `s42`.
  - **Hardening Gate at `step = 960`:** Clear `SharedMaskCache`, install deterministic gate (`set_gate(model, None)`) **BEFORE** computing `val_ce_before`, then freeze `log_alpha` (`+20 / -20`, `requires_grad=False`), compute `val_ce_after`, write `hardening.json`, assert `val_ce_after - val_ce_before < 0.003`.
  - **Save Order (Crash-Safe):** Save `rewire_state.safetensors`, `lora_export/`, `survivors.json`, `steps.jsonl`, `config.json` **before** running hardening assertion or eval; write `complete.json` (with `identity_sha256`) only after all invariants pass.

### 4.4 Stages 2C & 3C — Matched Controls (`run_phase_e_train_controls.py`)
- **Arm B (`Reset-L₀`, `2` runs):** `reset_l0_s42`, `reset_l0_s43` — loads exact survivor IDs from `s42`/`s43`, freezes `log_alpha ∈ {+20, -20}`, resets `A ~ N(0,1)/√4096` and `B = 0`, trains `1,024` steps at `B_eff = 16`, `read_lr = 3.0e-3`, `warmup = 32`, cosine to `0`, `λ = 0`, exact same `full_order` data permutation, final step-1024 checkpoint only.
- **Arm C (`Random LNM`, `M = 8` runs, `m0..m7`, seeds `1500 + 17*m`):**
  - Reference survivor set: `s42` (recorded in manifest; if `s42` and `s43` differ by `> 2×` in `nz`, log warning).
  - Exclusion set: `E = survivors(s42) ∪ survivors(s43)` (strictly excluded per layer!).
  - Within each layer `l` with `n_l > 0` survivors, sample `n_l` distinct non-survivor indices whose `down_proj` column L2 norm is within `±10%` of each target survivor's norm (widen to `±15%` only if `< 20` candidates; log `realized_norm_ratio` and `widened_count`).
  - Identical training recipe to Arm B (`1,024` steps, `B_eff = 16`, `read_lr = 3.0e-3`, `λ = 0`, final checkpoint only, zero `val473` peeking).
- **Timing Gate:** Immediately after `reset_l0_s42` finishes, write `timing_projection.json` (`sec_per_step`, `min_per_run`, `projected_total_hours`, `est_cost_usd`). If `--max-projected-hours` is exceeded, exit cleanly without corrupting state.

### 4.5 Track 2 `k=2` Go/No-Go Gate (`run_phase_e_vllm_eval.py --mode k2_gate`)
Evaluates `base` and `dense_k2` on full `test-1319` (`+ MATH-500`) in vLLM BF16 and writes `track2_gate.json`:
- Compute `delta_tm_pp = 100.0 * (tm_dense_k2 - tm_base)`, paired McNemar `b` (`base wrong, dense right`), `c` (`base right, dense wrong`), and exact one-sided binomial `p_mcnemar_greater = P(Bin(b+c, 0.5) >= b)`.
- **Decision Rule (strictly pre-specified; tightened per `review-fbd663c` P1-3):**
  - **`AUTO_GO`**: `delta_tm_pp > 0.0` **AND** `p_mcnemar_greater < 0.05` (no un-significant `+1.0 pp` bypass!).
  - **`BORDERLINE_PAUSE`**: `delta_tm_pp > 0.0` AND `p_mcnemar_greater >= 0.05` (script exits with code `10` so researcher reviews `val ΔCE`, subgroup lift, phrasing audit, and `MATH-500` OOD delta before proceeding).
  - **`NO_GO`**: `delta_tm_pp <= 0.0` (script runs Exp A/B/C vs `base`, archives the negative result, and stops with exit code `0`).

### 4.7 Optional Hard-Filtered RFT Scout (`run_phase_e_prepare_hard_rft.py`, `--track hard_rft_scout`)
- Triggered when unfiltered `k=2` hits `BORDERLINE_PAUSE` due to `8/8` easy-prompt dilution (DART-Math / DAPO frontier rule).
- Reuses exact locked `7,000 / 473` split; samples `G = 8` single-BOS rollouts (`T = 0.7`, `top_p = 0.95`, `seed = 2026`), streaming all `59,784` scored completions incrementally per chunk to `hard_rft_raw_rollouts_{train,val}.jsonl.gz` (before any yield check) alongside a P1-2 phrasing audit (`wrong_with_gold_in_final_para_pct` overall and on `7/8` & `0/8` boundaries + `hard_rft_boundary_audit.json`).
- Filters to `1 <= n_correct <= 7` (dropping `8/8` easy and `0/8` unsolved), taking the first correct uncapped completion per prompt (equal weight `1` per frontier prompt).
- Trains Dense Rank-1 LoRA (`3.0` epochs on `~2,400` frontier items, `r = 1`, `alpha = 1`, `B_eff = 16`), evaluates on full `test-1319` + `MATH-500` under the tightened `p < 0.05` gate (`hard_rft_gate.json`), and if comparing filtering efficacy vs unfiltered `k=2`, requires a matched-size random-solvable control trained for the same `3.0` epochs.

### 4.6 Evaluation, Scorer & Analysis Spec (`run_phase_e_vllm_eval.py` + `run_phase_e_analyze.py`)
- **vLLM Greedy Eval:** `temperature=0.0`, `max_tokens=1024` (`GSM8K test-1319`) and `max_tokens=1536` (`MATH-500`), `stop_token_ids=[128001, 128009]`, `enable_lora=True`, `max_lora_rank=8` (compatible across vLLM v0.6–v0.16+), `dtype="bfloat16"`. Pass pre-tokenized `{"prompt_token_ids": ...}` (`add_special_tokens=False`) to every `llm.generate` call and assert single leading BOS (`128000`) on every returned `RequestOutput`. Save full `responses.jsonl` + `config.json` + `summary.json` (including `per_item`) + `complete.json` per model (for both GSM8K and MATH-500).
- **Dual Scorer Guard:** Score every GSM8K response with both `True-Math` and `flexible-v3`; log every `v3_ok_tm_miss` ID; assert `tokens_mean > 10.0` (collapsed controls flagged without crashing other models) and `v3_ok_tm_miss <= 5`.
- **Stage 1 CE Decomposition on `val473`:** Exact additive 3-coarse (`formatting_delim`, `numeric_op`, `reasoning_prose`) + 6-fine (`newlines_eos`, `syntax_markup`, `digits_only`, `math_ops`, `discourse_transitions`, `reasoning_prose_body`) + `post_equals_digit` + 1st-vs-2nd `<<` occurrence, with `10,000`-resample problem-level paired bootstrap 95% CIs (`FP32` logits). Note Llama-3.1 EOS token ID (`128009`) explicitly included in `newlines_eos` and `formatting_delim`!
- **CPU Experiments A, B, and C:** Run `scripts/analyze_test1319_behavior.py` directly on each track's `test-1319` responses against pinned `openai/gsm8k` parquet (zero missing-text risk):
  - **Exp A:** Headline `TM`, `v3`, McNemar vs Base, fixes/regressions, flip rates, conditional lengths.
  - **Exp B:** All 4 axes (`steps_1_2 / 3_4 / 5+`, `DAG depth 1–2 / 3–4 / 5+`, `math tiers`, `%/$/÷/frac/multi-op` + `2×2` deconfounded interactions) with exact 10-test BH-FDR `q`-values and multivariable OLS.
  - **Exp C:** All 9 teacher-fidelity metrics (`dense_regression_repro`, `exact_wrong_answer_agree`, `directional_flip_agree`, `cohen_kappa_vs_dense`, `flip_set_jaccard`, `intermediate_op_jaccard_mean`, etc.) + exact Mann-Whitney U (`2` `Reset-L₀` vs `8` `Random LNM`).
  - **OOD Bonus (`MATH-500`):** Overall + `L1..L5` accuracy, length, cap rate, and `Reset-L₀` vs `Random LNM` comparison.
- **Neuronpedia `J-Lens` & `R-Lens` Decoding + Subspace / SVD Audit:**
  - Load `Llama-3.1-8B-Instruct_jacobian_lens.pt` and `Llama-3.1-8B-Instruct_rlens.pt` (`J[0..30]` `[4096, 4096]` FP16, identity `I` for layer `31`).
  - **Orientation Sanity Check (mandatory before decoding):** Verify on Layer 30 random vectors whether `J[30] @ v` or `J[30].T @ v` has higher cosine similarity with exact 1-layer Jacobian / identity diagonal, and assert `cos > 0.5`!
  - Compute for every sparse seed, Reset-L₀, and Random LNM draw: (a) 18 formatting probes `max|z|` in Logit / J-Lens / R-Lens space, (b) `1,000`-draw real-neuron null, (c) full principal-angle spectrum (`cos_spectrum`), `O(S, R)` overlap, and `C(R ← S)` write-energy coverage in raw + J-Lens + R-Lens spaces, and (d) top-$k$ SVD of winning vs losing `Random LNM` write subspaces (`J/R-Lens` top-token readouts).

- **Hard-RFT:** Paired-conclusion answer-placement test (after Wave 2).

### 4.8 Four-Regime Small-Gap Sparse Instrumentation & Unified Functional Diagnostics (Wave 0–2)
Extends the existing Hard-Concrete `FastRewireMLP` pipeline without altering Gold's historical `identity_sha256` when optional flags remain at their defaults:
- **Small-Gap Sparse Telemetry (`scripts/run_phase_e_train_sparse.py`):**
  - Logs `background_exp_active` ($\sum_{i: z_{\text{det},i}=0} P(m_i>0)$), `p90_la`, `p99_la`, `p999_la`, `survivors_per_layer`, `current_lambda`, and competing gate-gradient norm ratios (`grad_task_mask_norm`, `grad_l0_mask_norm`, `rho_gate_grad`, `rho_cand`, `rho_bg`) on every logging step with zero extra backward passes.
  - **4-Point Freeze Trajectory at `step == freeze_after_step`:** measures `val_ce_stochastic` (Monte Carlo sampled masks via `--mc-eval-passes`, default `2`) → `val_ce_soft` (deterministic continuous gate) → `val_ce_hard` (binary `+20/-20`) → `val_ce_final_consolidated` (after consolidation polish steps). Reports normalized drift $D_{\text{freeze}}^{\text{raw}} = (L_{\text{hard}}-L_{\text{stoch}})/\Delta L_D$, $D_{\text{freeze}}^{\text{post}} = (L_{\text{final}}-L_{\text{stoch}})/\Delta L_D$, and `norm_drift_tier` (`collapsed_zero_neurons` when `nz == 0`, `poor_recovery` when `val_ce_recovery < 0.50`, else `<2%` `excellent`, `<5%` `acceptable`, `<10%` `investigate`, `>=10%` `high_background_drift`).
  - **Enforced Seed Health Gate (`_check_seed_health`):** By default (unless `--allow-hardening-drift` is explicitly passed for debugging), `_run_one_seed` refuses to write `complete.json` and halts before `s43` if `nz == 0`, `val_ce_recovery < 0.50`, `abs(norm_drift_post) >= 0.10`, or `abs(raw_ce_drift) > 0.003`. On `s42`, `high_background_drift` halts immediately without wasting a λ recalibration retry; after a λ recalibration retry (`sum_s2`), the retry summary is health-checked before locking `lambda_final` or running `s43`.
  - **Consolidation-Only LR Floor (`--consolidation-lr-ratio`, default `0.0`; legacy `--min-lr-ratio`, default `0.0`):** Wave 2 small-gap runs (`k2`, `hard_rft`) pass `--consolidation-lr-ratio 0.10`, keeping the discovery cosine schedule (`steps 1..freeze_after_step`) **identical to Gold** and flooring the LR at `0.10 × peak` only during post-freeze consolidation (`steps > freeze_after_step`).
  - **Optional Constrained Hard-Concrete (`--target-k`, `--dual-lr`) & Run-Tag Isolation (`--run-tag`):** Dual-ascent Lagrange update $\lambda_{t+1} = \mathrm{clip}(\lambda_t + \eta_\lambda (\text{exp\_active} - K_{\text{sched}}) / \max(K_{\text{sched}}, 1), 0, 1)$ with log-linear $K_{\text{sched}}$ annealing from full width at `warmup_steps` to `target_k` by `75%` of `freeze_after_step`. Setting `--target-k K` automatically sets `run_tag = targetk<K>`, writing outputs to `sparse_{regime}_targetk<K>_s{seed}` and `lambda_calibration_targetk<K>.json` so baseline runs are never clobbered.
  - Optional keys (`min_lr_ratio`, `consolidation_lr_ratio`, `target_k`, `dual_lr`, `run_tag`) are written into `cfg` only when non-default, preserving completed Gold `identity_sha256` hashes.
- **Extended Per-Token CE Decomposition (`ce_decomp` in `scripts/run_phase_e_analyze.py`):**
  - Always computes and saves `dense_profile` (Dense vs. Base alone, zero sparse checkpoints required) in `ce_decomp_val473.json`, plus attaches `"extended"` per sparse/control model.
  - **10 disjoint token roles (`EXTENDED_TOKEN_CATEGORIES`):** `eos_eot`, `delimiters`, `post_answer_trailing_numbers`, `post_answer_prose`, `final_answer_number`, `intermediate_digits`, `arithmetic_ops`, `conclusion_markers`, `intro_prose`, `intermediate_prose` (isolating both trailing numbers and post-answer words where the model chooses to stop vs continue).
  - **Position bins:** 10 disjoint normalized deciles (`decile_0..decile_9`) plus overlapping tail windows `final_16_tokens` and `final_32_tokens`.
  - **Cancellation & concentration:** $\Delta\mathrm{CE}^+$, $\Delta\mathrm{CE}^-$, `gross_movement`, `cancel_ratio` ($\Delta\mathrm{CE}^- / \Delta\mathrm{CE}^+$), scale-free $\mathrm{PR}_{\text{token}} = (\sum d_t^+)^2 / \sum (d_t^+)^2$, `f_tok = pr_token / n_tokens`, `top_1pct_share`, `top_5pct_share`, `top_10pct_share`, and `n_problems_for_50pct_pos`.
- **Common Functional Ruler — Dense-to-Sparse Forward KL (`dense_kl` in `scripts/run_phase_e_analyze.py`):**
  - Computes token-weighted exact FP32 forward KL $R_{\text{KL}} = 1 - \mathbb{E}[D_{\text{KL}}(\pi_D\|\pi_S)] / \mathbb{E}[D_{\text{KL}}(\pi_D\|\pi_0)]$ with raw numerator, raw denominator, and paired problem-level bootstrap 95% CIs across up to 3 prefix banks (`regime_val`, `gsm8k_base_rollout`, `math500_base_rollout`; deterministic cap `--kl-max-items`, default `200`). Raises `FileNotFoundError` (never silently skips) if no sparse/control adapters exist. Saves `analysis/dense_forward_kl.json`.
  - Auto-downloads missing Neuronpedia `J/R-Lens` files into `--lens-dir` inside `run_lens_and_subspace_audit`.
- **Fresh-Pod Mirror Auto-Restore, Sparse-Only vLLM Eval & Wave 1–2 Tracks:**
  - `run_phase_e_train_sparse.py`, `run_phase_e_analyze.py`, and `run_phase_e_vllm_eval.py` auto-restore missing local NVMe inputs/checkpoints from `--mirror-root` (`/workspace/...`), checking `complete.json` before trusting mirrored units.
  - `run_phase_e_vllm_eval.py` adds `--mode k2_sparse` and `--mode hard_rft_sparse` (evaluating `base`, `dense`, `sparse_s42`, `sparse_s43` without requiring all 10 controls).
  - `run_phase_e_track.sh` adds `wave1_diag`, `wave2_s42_probe` (`s42`-only inspect-before-`s43` probe), `wave2_hard_rft_sparse`, `wave2_k2_sparse`, and `wave2_sparse` (all `NO_STOP=1`, `/root/` caches, enforced health gate, `--consolidation-lr-ratio 0.10`, optional `--override-hard-rft-gate`).

### 4.9 Wave 4 Regime Registry, Mirror-Safe Controls & Wave 3 B1/B2 Causal Suite Contract
- **Centralized Regime Registry (`pilot_eval/phase_e_common.py`):**
  - `PHASE_E_REGIME_SPECS` defines `data_subdir`, `gate_file`, and `eval_modes` once for `gold`, `k2`, `hard_rft`, `opsd`, and `opd` (with `PHASE_E_TRAIN_REGIMES`, `PHASE_E_ANALYZE_REGIMES`, `PHASE_E_VLLM_EVAL_MODES`, `get_regime_spec`, `regime_data_subdir`, `parse_vllm_eval_mode`, and `ensure_regime_data_files_from_mirror`).
  - `run_phase_e_train_controls.py` adds `prepare_controls_inputs` (mirror auto-restore for `dense_{regime}`, `sparse_{regime}_s{42,43}`, and regime train/val JSONLs).
  - `run_phase_e_vllm_eval.py` restores missing random LNM control LoRAs from `mirror_root` before checking `missing_rand` (still failing loudly if missing in both local and mirror) and keeps `_model_id` hashes unchanged.
  - `scripts/analyze_test1319_behavior.py` dynamically loops over all `dense_<regime>` models (except `dense_offgrpo`) so `hard_rft`, `opsd`, and `opd` automatically receive Exp C fidelity + exact Mann-Whitney U tests.
  - `scripts/run_phase_e_track.sh` adds direct Wave 4 tracks: `wave4_gold_controls`, `wave4_hard_rft_controls`, `wave4_k2_controls` (controls → full single-BOS vLLM `test-1319` + `MATH-500` → `ce_decomp,dense_kl,behavior,lenses`, skipping `prepare_data`/`train_dense`/`train_sparse`/`parity_gate`).
- **Wave 3 Causal & Activation Suite (`scripts/run_phase_e_causal_ablation.py`, `--track wave3_causal`):**
  - **B1 (`run_b1_activations` / `collect_b1_activation_shifts`):** Paired `fast_rewire_off` vs rewired forward passes measuring signed `Δa`, unsigned `‖Δa · w_i‖` (`mean_write_norm`), `rms_write_norm`, `sign_coherence`, 10-role (preserving `gold` on GSM8K rollouts and `\boxed{...}` span parsing on `MATH-500` rollouts) and decile/`final_16_tokens` breakdowns, top-5 +/- contexts, GSM8K-vs-MATH-500 write ratios, and J/R-Lens `signed_z` sign resolution (`promotes`/`suppresses` when `sign_coherence >= 0.5`, else `mixed_net_promotes`/`mixed_net_suppresses`; tagged `attribution_note: whole_model_rewired_minus_base_includes_upstream_layers`). Includes `lens_audit_sha256` in B1 unit identity, fails loudly on missing rollout banks unless `--allow-missing-rollouts` / `--skip-math500`, and uses per-seed `complete.json` sealing with strict mirror restore (`require_complete_seal=True`).
  - **B2 (`run_b2_surgical_ablations` / `export_ablated_peft_lora`):** Exports exact Rank-1 PEFT LoRAs by zeroing targeted `(layer, idx)` rows in both `gate_proj.lora_B.weight` and `up_proj.lora_B.weight` (`strict_active=True`, `lora_A` and non-target rows untouched bitwise, verified FP32/BF16 logit parity). Evaluates via one persistent single-BOS vLLM BF16 LoRA engine on `test-1319` + `MATH-500` (fails loudly if `math500_test.jsonl` missing unless `--skip-math500`), using the blank-line-invariant `gold_in_final_sentence` phrasing audit (plus `blank_lines_mean`, `frac_with_blank_line`, and legacy `gold_in_final_para` fields), paired McNemar two-sided p-values vs BOTH `unablated` and `base`, and BH-FDR `q`-values across all `n_hypothesis_tests`.
  - **Curated & Dynamic Neuron Groups (`build_b2_ablation_plan`):** Raises `ValueError` on any missing expected survivor (never silently shrinks named groups) and refuses empty plans:
    - `gold s42` (7n): `L26 #2189` (`=`), `L20 #2269` (`**`), pair, `L6` `\n` (`#3810`, `#9093`), all 4 OOD suspects, other 3 non-suspects.
    - `gold s43` (5n): `L27 #9267` (`####`), `L31 #8881` (`digits 0-9`), pair, early/mid 3.
    - `hard_rft s42/s43` (11n/8n): `L30 #1457` (`\n +6.1σ`), shared 5 core `L27-L29` neurons, pair, non-core except `L30 #1457`, all non-core.
    - `k2 s42/s43` (9n/13n): shared 5 core `L27-L29` neurons, all non-core, `L27 #5147`, `L29` core 4.
    - Dynamic fallback for future `opsd`/`opd` regimes (shared-across-seeds, seed-unique, late `L>=24` vs early/mid `<24`, top-4 read-norm LOO, plus `--plan-mode loo|preset+loo`, `--ablate`, and `--ablation-spec-json`).
  - Zero modification to Gold `identity_sha256` hashes (verified via `build_sparse_run_cfg` and `build_control_run_cfg`); all GPU stages call `ensure_base_model_present` for fresh-Pod safety; `b2` logs warnings on `v3_ok_tm_miss > 5` or `tokens_mean <= 10.0` rather than aborting sibling ablations.

---

## 5. Content-Addressed Resume, Durability & Pod Rules

Incorporating every Phase D review fix (`P1-1..P2-3`) and `docs/agents/experiment-lessons.md`:
1. **`identity_sha256` binding:** Every unit (`dense`, `sparse`, `control`, `eval`) hashes `{model_rev, dataset_sha256, checkpoint_sha256, hyperparams, prompt_template_sha256, max_tokens}` and writes it into `config.json`, `summary.json`, and `complete.json`. Resume skips a unit **if and only if** `complete.json` exists, parses cleanly, matches `identity_sha256`, and passes count/integrity checks (`n == 1319` for `test-1319`, `n == 500` for `MATH-500`).
2. **Unlink before overwrite:** Whenever a unit is re-run, `complete.json` is unlinked **first** before writing new outputs; any abort/failure exits **without** writing `complete.json`.
3. **Container & Cache Rules:**
   - Recommended RunPod image: official `vllm/vllm-openai` (matched PyTorch + vLLM, zero `deep_gemm` patch needed) with `≥ 120 GB` container disk.
   - `export HF_HOME=/root/.hf_cache PIP_CACHE_DIR=/root/.pip_cache HF_HUB_ENABLE_HF_TRANSFER=0`.
   - Clone repo to `/root/spar-pilot`, models to `/root/models/`, lenses to `/root/lenses/`.
   - Copy completed artifacts to `/workspace/neuron-audit/c-attribution/phase-e/` via `shutil.copyfile` (never `shutil.copy2`) and upload to HF after each stage.
   - **Pod never auto-stops by default** (`NO_STOP=1`).

---

## 6. CPU Unit-Test Acceptance Criteria (`tests/test_phase_e_contracts.py`)

Before launching ANY GPU Pod, `pytest tests/test_phase_e_contracts.py` MUST pass 100% on CPU (using `fastai-env` with torch, zero skips, zero downloads):
1. **`test_split_7000_473_deterministic_and_disjoint`:** Verifies exact `7,000/473` sizes, disjointness, determinism across calls, and zero overlap with mock test rows.
2. **`test_llama3_tokenization_no_double_bos_and_single_eot`:** Uses a mock Llama-3 tokenizer with `<|begin_of_text|>` (`128000`) and `<|eot_id|>` (`128009`), verifying single BOS, exact prompt/completion boundary, single supervised `<|eot_id|>`, and loud rejection if double BOS or missing `<|eot_id|>` occurs.
3. **`test_k2_first_correct_filter_no_length_cherry_pick`:** Verifies completion `0` wins over shorter correct completion `1`, completion `1` wins when `0` is wrong or capped, and `(wrong, wrong)` drops cleanly.
4. **`test_fast_rewire_bf16_trunk_fp32_trainables_and_padding_invariance`:** On a tiny Llama-shaped toy model, verifies base weights stay `bfloat16`, `rewire_*` stay `float32`, zero-change at step 0 (`B = 0`), and right-padded `microbatch = 4` matches unpadded `microbatch = 1` loss & gradients within tolerance.
5. **`test_export_rewire_to_peft_lora_exact_equivalence`:** Hardens a toy `FastRewireMLP` to binary `z ∈ {0, 1}`, exports via `export_rewire_to_peft_lora`, loads into real `peft.PeftModel`, and asserts `max|logits_rewire - logits_peft| < 1e-5` (FP32) and `< 5e-3` (BF16), exact row sparsity (`nnz(B) <= nz`), and exact `adapter_config.json` schema.
6. **`test_lambda_band_calibration_and_s43_lock`:** Verifies `s42` band rule (`in_band` keeps $\lambda$, `nz < 6` halves once, `nz > 50` doubles once, and `s43` locks the final $\lambda$).
7. **`test_track2_go_nogo_gate_decisions`:** Verifies `AUTO_GO` (`+1.2 pp` or `+0.6 pp` with `p < 0.05`), `BORDERLINE_PAUSE` (`+0.4 pp`, `p = 0.25`), and `NO_GO` (`-0.2 pp` and `0.0 pp`).
8. **`test_identity_sha256_resume_and_abort_safety`:** Reproduces Phase D `P1-1` scenario: changing `max_tokens` or adapter hash invalidates resume, unlinks old `complete.json`, and an aborted re-run is never skipped on subsequent restart.
9. **`test_llama3_ce_decomp_taxonomy_and_l31_lens_boundary`:** Verifies `<|eot_id|>` (`128009`) lands in `newlines_eos` / `formatting_delim` with exact additivity (`< 1e-6`), and Neuronpedia `J[0..30]` + Layer `31` identity transport works cleanly with `O(S,R)` / `C(R←S)` identities.
10–20. Existing Phase E & Hard-RFT loop, export, parity, P1/P2 review regression, and BF16 lens-orientation contract tests.
21. **`test_21_extended_token_profile_cancellation_pr_and_additivity`:** Verifies 10-role extended taxonomy (including `post_answer_trailing_numbers` and `post_answer_prose` vs `final_answer_number` vs `eos_eot`), exact additivity (`< 1e-9`) across all 10 categories and 10 deciles, exact `cancel_ratio`, and exact scale invariance of `pr_token`/`f_tok`.
22. **`test_22_dense_forward_kl_math_and_peft_multi_adapter_swap`:** Verifies `compute_prefix_kl_recovery` exact ratio & bootstrap CIs, plus real `peft.PeftModel` multi-adapter swap across a 7-module `dense` LoRA and 2-module `sparse_s42` LoRA (`KL(D||D)==0`, `R_KL==1` when equal, `0` when zero `B`, all params stay frozen after `disable_adapter()`/`set_adapter()`).
23. **`test_23_small_gap_sparse_instrumentation_and_constrained_hc`:** Verifies 4-point freeze trajectory (`val_ce_stochastic` → `val_ce_soft` → `val_ce_hard` → `val_ce_final_consolidated`), normalized drift & tier, background/quantile/gradient-ratio telemetry, `consolidation_lr_ratio=0.10`, and Constrained Hard-Concrete dual `current_lambda` increase when `exp_active > k_sched`.
24. **`test_24_wave2_vllm_sparse_modes_and_hard_rft_data_dir_resolution`:** Verifies `k2_sparse` and `hard_rft_sparse` model spec lists and `resolve_regime_data_dir("hard_rft", ...)` fallback.
25. **`test_25_norm_drift_tier_and_seed_health_reject_dead_and_high_drift_models`:** Verifies `nz=0` returns `collapsed_zero_neurons`, low recovery returns `poor_recovery`, `high_background_drift` fails `_check_seed_health`, and failed recalibration retries are caught before `s43`.
26. **`test_26_consolidation_lr_matches_gold_during_discovery_and_floors_post_freeze`:** Verifies discovery steps `1..freeze_after_step` match Gold's exact LR multiplier when `consolidation_lr_ratio=0.10`, while post-freeze steps stay floored at `0.10`.
27. **`test_27_target_k_run_tag_isolation_prevents_baseline_clobber`:** Verifies `--target-k 8` auto-resolves to `run_tag="targetk8"`, isolates output directories & calibration JSONs, and leaves default Gold `identity_sha256` keys untouched.
28. **`test_28_fresh_pod_mirror_restore_and_dense_kl_fails_loud_when_missing`:** Verifies fresh-pod auto-restore from `mirror_root` (rejecting incomplete mirrored units without `complete.json`) and verifies `run_dense_forward_kl` raises `FileNotFoundError` when sparse adapters are missing.
29. **`test_29_regime_registry_extensibility_and_gold_hash_stability`:** Verifies centralized `PHASE_E_REGIME_SPECS` covers `gold`/`k2`/`hard_rft`/`opsd`/`opd`, `parse_vllm_eval_mode` parses all modes and rejects unknowns, mirror data restore and gate enforcement work for `opsd`/`opd`, and Gold `identity_sha256` stays unchanged.
30. **`test_30_wave4_fresh_pod_controls_and_vllm_eval_mirror_restore`:** Verifies `prepare_controls_inputs` and `run_phase_e_vllm_eval._build_track_model_specs` restore `hard_rft` data, dense, sparse, and all 8 random LNM controls from an empty local disk while failing loudly if any control is absent from both local and mirror.
31. **`test_31_behavior_analyzer_exp_c_covers_hard_rft_and_opsd`:** Verifies dynamic Exp C discovery covers `hard_rft` and `opsd` with populated `per_model` and `reset_l0_vs_lnm_rank_tests`.
32. **`test_32_export_ablated_peft_lora_exact_equivalence_and_guards`:** Verifies `export_ablated_peft_lora` zeroes targeted `lora_B` rows (preserving `lora_A` and other rows bitwise), rejects inactive/out-of-bounds targets, and matches `FastRewireMLP` logits with targeted `z=0` (`< 1e-5` FP32, `< 5e-3` BF16).
33. **`test_33_wave3_b1_activation_shifts_alignment_signs_and_lens_join`:** Verifies `collect_b1_activation_shifts` token alignment, signed vs unsigned write magnitudes, 10-role sums, `sign_coherence`, and J/R-Lens sign resolution.
34. **`test_34_wave3_b2_presets_phrasing_audit_and_opsd_fallback`:** Verifies `build_b2_ablation_plan` curated groups (`gold`, `hard_rft`, `k2`), dynamic `opsd` fallback, custom `--ablate` parsing, and `compute_gsm8k_phrasing_audit` (`gold_in_final_para`).
35. **`test_35_wave3_interrupted_stage_resume_and_identity_invalidation`:** Verifies per-unit `complete.json` sealing, fresh-pod mirror restore, and identity invalidation on changed ablated neuron hash or `max_tokens`.
36. **`test_36_p1_1_phrasing_audit_blank_line_invariant_and_blank_line_counts`:** Verifies `gold_in_final_sentence` rejects Gold-style wrong answers without blank lines, stays invariant between `\n` and `\n\n`, and tracks `blank_lines_mean` / `frac_with_blank_line`.
37. **`test_37_p1_2_rollout_join_preserves_gold_and_math500_boxed_roles`:** Verifies `_join_responses_with_prompts` preserves `gold` and `answer_format` so GSM8K distinguishes `final_answer_number` vs `post_answer_trailing_numbers` and MATH-500 labels `\boxed{...}` tokens accurately.
38. **`test_38_p1_3_missing_inputs_fail_loud_and_lens_hash_in_b1_identity`:** Verifies B1 without rollout banks and B2 without `math500_test.jsonl` raise `FileNotFoundError` instead of sealing `complete=True`, and `lens_audit_sha256` participates in B1 unit identity.
39. **`test_39_p1_4_strict_curated_presets_all_6_seeds_and_real_survivors`:** Verifies `build_b2_ablation_plan` raises `ValueError` on missing curated neurons or empty plans, covers all 6 seeds (`gold`/`hard_rft`/`k2` `s42`/`s43`), and validates against all 6 real `survivors.json` files.
40. **`test_40_p2_unsealed_mirror_rejected_b1_low_coherence_b2_base_pvals_and_real_gold_cfg`:** Verifies `ensure_unit_present_from_mirror` rejects unsealed directories, low `sign_coherence` labels `mixed_net_promotes`, B2 reports paired vs-base McNemar p-values + BH-FDR `q`-values, and real `build_sparse_run_cfg` / `build_control_run_cfg` preserve canonical Gold hash keys.
