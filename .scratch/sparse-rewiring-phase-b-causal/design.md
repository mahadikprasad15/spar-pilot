# Phase B Run 1: Causal & Mechanistic Evaluation Suite — Working Design

**Status:** `ready-for-review`
**Date:** 2026-12-07
**Spec reference:** `.scratch/sparse-rewiring-phase-b-causal/spec.md`
**Implementation:** `scripts/run_phase_b_causal_suite.py`
**Unit tests:** `tests/test_phase_b_causal_suite.py` (7/7 CPU tests passing in 0.42s)

---

## 1. Architectural Strategy: Single-Load Base Model + Reversible In-Memory Overlays

Loading `Qwen/Qwen2.5-1.5B-Instruct` in FP32 (`~6 GB` weights) repeatedly across 4 sparse arms, 4 dense adapters, and 5 Offline-GRPO checkpoints would waste memory churn and risk stale PEFT adapter states (see `experiment-lessons.md`: PEFT `disable_adapter()` previously leaked/unfroze state).

Instead, `run_phase_b_causal_suite.py` enforces a **single frozen base model** lifecycle:

```text
Load Qwen2.5-1.5B-Instruct ONCE (FP32 IEEE, eager attention, .eval())
  └── rm.install(model, rank=1) ONCE
        ├── Base untuned mode        : with rm.off(model):  (exact base MLP bit-for-bit)
        ├── Sparse arm mode (B1/B2/B5): load_sparse_rewire_state(ckpt) -> deterministic z_det
        │     └── Ablation mode (B2) : with ablate_sparse_neurons(model, S): (z_j = 0 for j in S)
        └── Dense LoRA mode (B3/B4)  : with dense_lora_overlay(model, adapter_dir, knockout_mlp_reads=K):
              ├── Automatically enters rm.off(model) so RewireMLP stays 100% bypassed
              ├── Attaches forward hooks on base Linear modules (q/k/v/o/gate/up/down_proj)
              └── Zeroes cloned lora_B[K[L], :] on gate_proj & up_proj -> exact base clamping
```

### Why Pure-PyTorch `dense_lora_overlay` (Instead of `peft`)?
1. **Zero `peft` dependency & zero base weight mutation:** Reads `adapter_config.json` (`r`, `lora_alpha`, `scale = lora_alpha / r`) and `adapter_model.safetensors` directly via `safetensors.torch.load_file`, attaching clean forward hooks `output + ((x @ A.T) @ B.T) * scale` onto `layers[L].{self_attn|mlp}.{proj}`.
2. **Coexists with `RewireMLP` without uninstalling:** `RewireMLP` re-registers the original `gate_proj`, `up_proj`, `down_proj` under their exact attribute names; when `rm.off(model)` is active, `RewireMLP.forward(x)` calls `self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))` directly, firing the LoRA hooks identically to a bare `Qwen2MLP`.
3. **Exact autoregressive KV-cache clamping:** Zeroing rows `j` of the cloned `lora_B` tensors for `gate_proj` and `up_proj` sets `Δgate_j(t) = 0` and `Δup_j(t) = 0` at every single forward and autoregressive generation step, cleanly reverting neuron `(L, j)`'s MLP read update to base (`a_j = SiLU(W_gate_base[j]·x) * (W_up_base[j]·x)`) — the exact Dense analogue of `z_{L,j} = 0` in sparse rewiring.
4. **Full Mac CPU testability:** Because `peft` is not installed in the local Mac Python environment, pure-PyTorch overlays let us unit-test the exact production code path on CPU against merged-weight ground truth (`< 1e-5`) before booting any GPU.

---

## 2. Stage-by-Stage Technical Design & Reviewer Scrutiny Points

### Preflight (`--check-paths` & `shared_base_val128_stream.json`)
- `DEFAULT_PATHS` binds the exact verified `sl-0` paths from the Gold, `k = 2`, and Offline-GRPO launch records (`pilot-2`, `sampling-sft-v1/l4-night-v1-train-k2`, `imports/offline-grpo-v1`, `pilot-4`). Any path can be overridden via `--config <json>`.
- `extract_prompt_ids` handles both `validation.items.json` (raw list with `prompt_tokens`) and `val128-k2-targets.json` (`dict['items']` with `labels` masking prompt tokens at `-100`).
- Runs untuned base `eval_val_ce` on `val_gold` (`expected ~0.5728`) and `val_k2` (`expected ~0.3117`) and caches the untuned base model's `val128` greedy completions (`shared_base_val128_stream.json`).

### Stage B1 (`collect_per_token_shifts`, `temporal_corr_matrix`)
- **Paired base vs. rewired forwards:** Matches `scripts/extract_survivor_shifts.py` and `pilot_eval/rewire_activation_shift.py`: Pass 1 runs under `with rm.off(model):` (fully untuned upstream residual stream), Pass 2 runs with deterministic rewired gates ON, and `Δa_j(t) = a_rewired(t) - a_base(t)`.
- **Unconfounded Gold vs. `k = 2` stream:** All 4 sparse arms run on `shared_base_val128_stream` (~28,000 identical tokens) AND on their own target (`val_gold` / `val_k2`).
- **4-category token classifier (`classify_token_str`):** Classifies every predicted next token `t + 1` into `prompt`, `formatting_delim` (newlines, LaTeX backslashes, `*`, `#`, brackets, colons, `<<`, `>>`, `boxed`), `numeric_op` (digits/arithmetic operators/`$`), or `reasoning_prose`.
- **Temporal twin correlation:** Saves `[T_total, N_surv]` float32 `Δa` matrices across `shared_base_val128_stream` and computes exact Pearson correlation matrices (`gold_s43 × gold_s42`, `k2_s42 × k2_s43`, `gold_s43 × k2_s42`, `gold_s43 × k2_s43`) to test whether `R-Lens` twins fire at the same token positions (with same or opposite sign).
- **Subtlety for reviewers to check:** `top_pos_contexts` and `top_neg_contexts` restrict candidate peaks to answer positions (falling back to all positions only if an item has zero answer tokens) so prompt boilerplate cannot crowd out answer firing contexts, while `by_category["prompt"]` still records prompt-side firing quantitatively.

### Stage B2 (`ablate_sparse_neurons`, Tier 1 CE LOO + Tier 2 Greedy)
- **Ablation hook:** Wraps `rm.deterministic_gate(log_alpha)` in a custom gate callable that clones `z` and sets `z[ablate_idxs] = 0.0` for affected layers, restoring exact previous `m.gate` callables in a `finally:` block.
- **Tier 1:** Runs `eval_val_ce` for all 62 individual survivors (`11 + 12 + 19 + 20`), sorting each arm by `|delta_ce|`.
- **Tier 2:** Runs batched greedy `val128` (`batch_size=32`, `cg.greedy` + `cg.score`, using `bool(scored["reward"])` so capped responses score `0` per protocol) for:
  - Intact baseline per arm,
  - Curated `priority_loo` union top-3 `|delta_ce|` drivers (intersected safely with actual loaded survivors), and
  - Curated functional groups separating formatting/stopping/length switches from late GSM8K syntax writers (`Gold`) and from `shared_l27_hub` / `non_format_candidates` (`k = 2`).
- **Incremental durability:** Writes `b2_sparse_ablations.json` atomically after each completed arm so even a mid-stage interruption preserves prior arms.

### Stage B3 (`compute_dense_lora_read_energy`, `build_energy_matched_dense_knockout`, `dense_lora_overlay`)
- **Read energy formula:** Exact Frobenius squared row-norm of the LoRA weight delta:
  $$e_{l,j} = \|\Delta W_{\text{gate},l}[j, :]\|_2^2 + \|\Delta W_{\text{up},l}[j, :]\|_2^2, \qquad \Delta W = \frac{\alpha}{r} B A$$
  computed without materializing `[8960, 1536]` matrices via `((B_scaled @ (A @ A.T)) * B_scaled).sum(dim=-1)`.
- **Matched control construction:**
  - `exact_sparse_control`: for each `(L, j)` in `exact_sparse`, picks the closest-energy unused neuron in the **same layer `L`** (not in `exact_sparse`).
  - `aligned_25`: top 25 non-sparse neurons from Dense Top-200 ranked by `||P_sparse u_j||_2` in `R-Lens` transported space (falling back cleanly to raw `down_proj` if `rlens_pt` is absent).
  - `control_25`: for each neuron in `aligned_25`, picks the unused non-sparse Dense Top-200 neuron (same layer preferred) minimizing `sub_cos + 0.0015 * |rank - a_rank|`, matching layer and Dense read energy while minimizing alignment to the sparse subspace.
- **5 conditions per Dense arm (`dense_k2`, `dense_gold`):** `intact`, `knockout_exact_sparse`, `knockout_exact_sparse_control`, `knockout_sparse_plus_aligned25`, `knockout_sparse_plus_control25` — all evaluated on both `val128` CE and greedy `val128` accuracy/length/style.
- **Important scoping caveat:** `knockout_mlp_reads` reverts `gate_proj` and `up_proj` LoRA rows (`B_gate[j]=0, B_up[j]=0`), leaving `down_proj` and attention (`q/k/v/o_proj`) LoRA weights intact. This mirrors sparse rewiring's exact read-only intervention; if Dense LoRA retains substantial behavior under MLP-read clamping, that cleanly measures how much of Dense LoRA lives in attention/`down_proj` or broader MLP redundancy.

### Stage B4 (`measure_final_hidden_effective_rank`)
- Hooks `layers[-1]` output (final pre-`model.norm` residual stream right before `lm_head`, matching the exact coordinate space of `R-Lens` transport).
- Evaluates all 4 Dense `checkpoint-64` adapters (`dense_gold`, `dense_k2`, `dense_offgrpo`, `dense_ongrpo`) on the identical `shared_base_val128_stream` answer tokens.
- Accumulates exact double-precision covariance $C = \frac{1}{T}\sum_t \Delta h_{\text{final}}(t)\Delta h_{\text{final}}(t)^T \in \mathbb{R}^{1536 \times 1536}$ and computes eigenvalues via `eigvalsh` → Participation Ratio $\text{PR} = (\sum \lambda_i)^2 / \sum \lambda_i^2$, `d90`, `d95`, `rms_delta_h_norm`, and `sparse_r2_explained` ($\sum_t \|\Delta h(t) Q_{\text{sparse}}\|^2 / \sum_t \|\Delta h(t)\|^2$).

### Stage B5 (Pre-Collapse Offline-GRPO Peek)
- Evaluates already-saved checkpoints (`step 32, 64, 128, 256, 512`) from `sparse-offgrpo-r1-scaled-s42` using `load_sparse_rewire_state` + `eval_val_greedy` (`batch_size=32`), logging `nonzero_z_det`, `accuracy`, `tokens_mean`, `capped`, and `repetition_loop`.
- **Caveat noted for interpretation:** Steps `< 960` have continuous unhardened `log_alpha` evaluated through `deterministic_gate` (`z_det > 0`), which is the exact same deterministic eval used during training checkpoints (`rewire_evaluation.evaluate_greedy`).

---

## 3. Known Edge Cases & Verification Coverage (`tests/test_phase_b_causal_suite.py`)

| Invariant / Potential Bug | Unit Test Verifying It | Status |
|---|---|---|
| `z_j → 0` ablation matches `rm.off(model)` bit-for-bit (`< 1e-6`) & restores gates | `test_sparse_ablation_reverts_exact_base_logits_and_ce` | Passed |
| `dense_lora_overlay` matches explicit merged LoRA (`< 1e-5`) while `RewireMLP` is installed & active; base weights never mutated | `test_dense_lora_overlay_matches_merged_and_base_clamping_recovers_base` | Passed |
| Dense MLP-read clamping (`B_gate[j]=0, B_up[j]=0`) recovers exact base logits in BOTH `forward()` and KV-cached `generate()` | `test_dense_lora_overlay_matches_merged_and_base_clamping_recovers_base` | Passed |
| B1 per-token `Δa_j(t)`, 4-category partition sums to total tokens, `temporal_corr_matrix` exact `+1/-1` | `test_b1_per_token_shifts_categories_and_temporal_corr` | Passed |
| B3 matched knockout sets are strictly disjoint and `aligned_cos > control_cos` | `test_b3_energy_matched_knockout_design` | Passed |
| B4 `PR = 1.0`, `d90 = 1`, `sparse_r2_explained = 1.0` on exact rank-1 final-layer perturbation | `test_b4_effective_rank_detects_rank1_perturbation_and_sparse_r2` | Passed |
| `cg.score()` uses `reward` (`0` if capped); style & repetition-loop regexes | `test_style_flags_and_token_categories` + `test_end_to_end_run_suite_all_5_stages_and_resume` | Passed |
| Full 5-stage `run_suite()` end-to-end + resumability skip check (`force=False`) | `test_end_to_end_run_suite_all_5_stages_and_resume` | Passed |

---

## 4. Runtime & Cost Estimate (1× A100-80GB, FP32 IEEE)

- **Preflight + base greedy stream:** ~1 min
- **Stage B1** (4 sparse arms × 2 streams × paired base/rewired forward): ~3 min
- **Stage B2** (62 fast CE LOO forwards + ~40 batched greedy `val128` evals @ `batch_size=32`, ~30s each): ~22 min
- **Stage B3** (2 Dense arms × 5 conditions CE + greedy): ~10 min
- **Stage B4** (4 Dense arms × 1 teacher-forced pass): ~1 min
- **Stage B5** (5 Offline-GRPO checkpoints × greedy): ~4 min
- **Total:** **~40–50 minutes** (~\$1.80–\$2.25 on A100-80GB).
