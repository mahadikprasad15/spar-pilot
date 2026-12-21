# Phase D review (`sparse-rewiring/phase-d` at `87474e3`)

Reviewed `pilot_eval/phase_d_common.py`, `scripts/run_phase_d_{ce_decomp,clean_gold,random_k}.py`, `tests/test_phase_d_contracts.py` and `.scratch/phase-d-controls-and-clean-gold/{spec,design}.md`. Checked them against the sealed `rewire_module.py`, `hard_concrete.py`, `rewire_training.py`, `sparse_rewiring_plan.py`, `sft.py` and `run_phase_b_causal_suite.py` on the same commit. Scope: launch blockers, silent failures, leakage, and schedule/dtype parity with Phases A–C.

Supersedes [the transcript pre-review](https://github.com/mahadikprasad15/spar-pilot/blob/claude/adoring-ramanujan-uform6/.scratch/sparse-rewiring-phase-d/review-transcript-pre-code.md). Its findings are resolved: the hybrid BF16 path is gone (training uses sealed `RewireMLP` in FP32 with TF32 matmuls); the SFT controls use a fixed 1,024-step schedule with no `val128` selection; there is a `448/64` internal LR split; `layer_norm_matched` has M = 8; GRPO is labelled descriptive. The torch contract test now exists and passes.

**Hold the A100 run until findings 1–3 are fixed.** Finding 1 is a guaranteed crash. Findings 2 and 3 would produce numbers that can't be compared with what they are meant to be compared with. Findings 4–6 are cheap and should land in the same change.

Tests in this container (Linux, Python 3.13, torch 2.16 CPU, transformers 4.57.6, peft): `pytest tests/test_phase_d_contracts.py tests/test_rewire_module.py` gives **44 passed**, including `test_sealed_rewire_fp32_frozen_mask_and_reset` (it ran; it did not skip). Without `peft` installed, two `test_rewire_module.py` tests fail with `ModuleNotFoundError`. Install it on the Pod.

## P0: Stage 2c crashes at step 960, every time, with nothing saved

At `step == freeze_step`, `_train_sparse_clean_variant` calls `_mean_ce(model, val_items)` for `val_ce_before_fp32` *before* freezing. At that point the modules still carry `cache.gate`, and `cache.clear()` already ran at the end of the step. `RewireMLP.gate_values()` calls `self.gate(layer, log_alpha)` without `training=False`, so `SharedMaskCache.gate` goes to `cached_u(layer)` and raises. `model.eval()` doesn't help, because the gate ignores module mode. The sealed loop avoids this because its `val_ce_fn` (`rewire_evaluation.py`) installs the deterministic gate first.

Evidence: reproduced on CPU with the sealed `rm.install(..., gate=cache.gate)` on a toy model: one `begin_step` / `draw_group` / forward / backward / `cache.clear()`, then an eval forward → `RuntimeError: SharedMaskCache has no cached u for layer 0; call draw_group() first`. The rewire state is only written after the loop ends, so ~30 min of A100 time is lost per attempt, and a rerun crashes in the same place.

Fix: for `ce_before`, swap in the deterministic gate (`rm.set_gate(model, None)`, measure, then `rm.set_gate(model, cache.gate)`), matching the sealed `val_ce_fn`. Add a CPU test that runs the 2c loop on a toy model for `total_steps=4, freeze_step=2`. That would have caught this, and nothing in the current suite exercises 2c.

[2c clear](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_clean_gold.py#L491) · [ce_before](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_clean_gold.py#L512-L520) · [gate path](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/pilot_eval/hard_concrete.py#L262-L282)

## P1: GRPO controls train on the `val128` stream and are scored on the same stream

`--include-grpo` loads `DEFAULT_SHARED_BASE_STREAM` (`shared_base_val128_stream.json`). `_train_frozen_mask_grpo_distill` trains on it: 320 steps over 16 batches, about 20 passes over the 128 items. It then computes `kl_recovery_pct` on the same `stream_items`. Arm A's 52.6% comes from `distill-r2`, which trained on the 512-question pool (`PC-D1`) and was evaluated on this held-out stream. So Arm B and every Arm C draw report in-sample KL recovery and set it beside Arm A's out-of-sample number. With K = 4 and ~20 epochs on 128 items, that biases B and C upwards by an unknown amount. It also contradicts the "zero `val128` peeking" contract. "Descriptive only" covers the missing p-value; it does not fix this bias.

Evidence: code inspection. Not run (no stream file here).

Fix: train the GRPO Arm B/C on the same 512-question pool and token stream `distill-r2` trained on, and evaluate on the `val128` stream only. If that pool isn't available, drop the GRPO arm rather than report in-sample numbers.

[stream load](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_random_k.py#L872-L873) · [train loop](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_random_k.py#L283-L312) · [eval on same items](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_random_k.py#L321)

## P1: Stage 2b is not the sealed Gold Dense recipe, so λ_clean and every Clean-vs-Raw comparison are off

The spec says Stage 2b uses the "exact Gold Dense LoRA recipe". The sealed Dense SFT (`sft.optimizer_settings`) is AdamW with `beta2 = 0.999` and a **constant** LR of 1e-4, with no warmup. `_train_dense_lora_variant` uses `betas=(0.9, 0.99)` and a cosine decay to 0 over the 64 steps, which spends roughly half the total LR. The consequences:

- `ΔCE_dense(clean)` comes from a weaker optimizer than the 0.3951 it is divided by. So `λ_clean = 6e-4 · ΔCE_clean / 0.3951` is biased low, and Stage 2c is under-penalised compared with Raw Gold.
- Any Clean-Gold vs Raw-Gold Dense comparison (accuracy, length, ΔCE) mixes the data change with the schedule change. That comparison is Stage 2's whole question.

Evidence: [`sft.py` L15-19](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/pilot_eval/sft.py#L15-L19) and `docs/pilot2-sft.md` ("constant schedule, no warmup") against [2b optimizer and schedule](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_clean_gold.py#L225-L233). Code inspection.

Fix: use beta2 = 0.999 and a constant LR. Also add a **Raw-Gold reproduction gate**: train raw Gold through the same Phase D 2b code before either clean variant, and require its `val128` ΔCE to match 0.3951 within a tolerance written into the spec. The 2b numbers can be trusted only after that passes.

## P2: Training data order differs from Phases A–C in Stage 2c and Stage 3

The sealed plan (`sparse_rewiring_plan.full_order`, D7) uses gold's saved order for epoch 1 and `random.Random(base_seed + e - 1)` reshuffles for epochs 2–16. Phase D does something else:

- **Stage 2c** repeats epoch 1's 64 batches 16 times (`batch_order[(step - 1) % n_batches]`).
- **Stage 3** shuffles once with `random.Random(seed)` and repeats that order every epoch. The seed is 42/43 for Arm B and `draw_seed` for each Arm C draw.

B vs C is still a fair comparison (every arm has one fixed order, and only the seed differs). But A vs B, the "trajectory effect", is confounded by data order, and 2c is not the sealed recipe the spec says it is. Code inspection.

Fix: build the step batches with `sp.full_order(training_ids, gold_order, steps=1024, examples_per_step=8, base_seed=42)` in both scripts. For Stage 3, use the same order for every arm, so data order is not a per-draw variable.

[2c](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_clean_gold.py#L460) · [Stage 3](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_random_k.py#L203-L205) · [sealed rule](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/pilot_eval/sparse_rewiring_plan.py#L327-L345)

## P2: The spec's hard invariants are recorded, not enforced, and missing inputs are skipped silently

- **Stage 1.** Spec §2.2 requires `|ΔCE_dense − logged| < 1e-4`, GRPO `|overall_kl_recovery − 0.526| < 0.01`, and `k_t_base ≥ −1e-7`. The code only stores `ref_delta_diff`. Nothing checks the 0.526. Negative KL is `clamp_min(0)`-ed away instead of asserted. The clamp also biases sparse KL slightly upwards wherever it fires. These checks are what prove Phase D scores the same sequences as Phases A–C, so a mismatch would currently go unnoticed.
- **Stage 1.** A missing items file, adapter or checkpoint goes into `results["skipped"]` and the run carries on. On the Pod a mistyped path produces a summary with arms missing and exit code 0.
- **Stage 2c.** Spec §3.2 asserts `val_ce_after − val_ce_before < 0.002` and the design gates on `4 ≤ nz ≤ 40`. The code writes both values but checks neither.
- **Stage 2.** `_resolve_batch_order` falls back to a fresh `Random(42)` shuffle if `order.json` doesn't parse, or if its IDs don't all match. Nothing is logged.

Fix: raise on each of these, and make Stage 1 fail on any missing input unless a `--allow-skip` flag is set. Record the batch-order source (`order_json` or `fallback`) in the summary.

[Stage 1 ref diff](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_ce_decomp.py#L304-L306) · [KL clamp](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_ce_decomp.py#L168-L174) · [silent skips](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_ce_decomp.py#L262-L283) · [hardening record](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_clean_gold.py#L521-L527) · [order fallback](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_clean_gold.py#L67-L86)

## P2: Responses are not saved, and a post-training assertion throws the run away

- AGENTS.md requires every run to save all responses as JSONL. `score_dual`'s `per_item` keeps flags and correctness but not the generated text, and nothing else writes it. None of the ~40 greedy evaluations can be rescored or audited afterwards. That matters most for Phase D, whose point is reading what the controls actually do.
- In Stage 3 (and 2b/2c), the trained snapshot is saved only after the cohort150 eval returns. `eval_greedy_dual_fp32` raises if `v3_ok_tm_miss != 0` or `tokens_mean ≤ 10`. My probe suggests the first is rare (flexible-v3 is the stricter scorer). Even so, a degenerate random draw that stops early would abort the regime after 1,024 steps, keeping neither its weights nor its outputs. A collapsed control is a legitimate result, and it should be recorded rather than crash the run.
- No per-run config file (model, adapter, prompt template, indices, decoding settings, scorer, seed) is written, which AGENTS.md also requires.

Fix: save the snapshot immediately after training. Write `responses.jsonl` (id, prompt indices, text, token ids, stop reason) before scoring. Keep score-invariant failures in the summary as flags, and make the CLI exit non-zero at the end. Write a `config.json` per run.

[per_item has no text](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/pilot_eval/phase_d_common.py#L249-L259) · [eval before save](https://github.com/mahadikprasad15/spar-pilot/blob/87474e3/scripts/run_phase_d_random_k.py#L751-L762)

## P2: The Stage 3 time budget is off by about 10×, by the design's own numbers

The design budgets Stage 2c (one 1,024-step run, 8 microbatches per step) at 25–35 min. Stage 3 runs the same 1,024-step × 8-microbatch loop for 4 Arm B runs, 26 draws and 9 LR-probe runs (~896 steps each), plus up to 10 secondary draws. Each run also does a 150-item greedy eval with a cap of 1,024. That is about 40 runs, but the design budgets them at 80–110 min in total. At the 2c rate it is roughly 15–25 h of A100 time. The 2c estimate may itself be pessimistic, but the two figures can't both be right.

Fix: read `sec_per_step` from the first Arm B run and extrapolate before letting the rest go. The run order already puts Arm B and the primary tiers first, which is right.

## Smaller

- The GRPO arm has no `complete.json` resume and saves no weights. A crash in draw 4 reruns Arm B and draws 0–3.
- Stage 2a picks the Plain closing by `val128` base NLL. That uses the base model only and picks among 3 options, so the effect is small. But selecting on `train-512` costs nothing and keeps `val128` untouched.
- `build_clean_gold_items` always appends EOS (both branches of the `if/elif` do the same thing). Check that raw items end in `<|im_end|>` alone (no trailing `\n` token). Otherwise Clean and Raw targets differ by one token beyond the markup.
- `sample_random_k_mask`'s nearest-norm fallback when the pool is empty is counted in `widened_count`, the same as a ±15% widening. Record it separately.

## Checked and correct

- `set_frozen_binary_mask` uses the deterministic gate with log α = ±20, so z is exactly 1 or 0. The B-row gradient hook keeps inactive rows at exactly 0, and with weight decay 0 they stay 0. `reset_rewire_reads` matches D10 (seed + layer, gate then up, B = 0). The contract test checks all of this, and it passes here.
- The Stage 3 SFT optimizer matches the sealed reads group: AdamW (0.9, 0.99), eps 1e-8, weight decay 0, clip 1.0 on reads, warmup 20, `sp.lr_multiplier` cosine to 0, 1,024 steps (64 × 16), loss summed and divided by the batch's supervised-token count. No `val128` touches any SFT control during training. Evaluation is the final snapshot under `set_strict_fp32()`.
- The backbone loads and stays in `torch.float32`. TF32 is switched on only in the training helpers and switched off before every evaluation.
- `dense_lora_overlay` turns the rewire modules off itself, so GRPO teacher logits are Dense-only. They are not contaminated by the student's reads.
- The decomposition is additive by construction (Σ over categories of `cat_sum / N_total`). The bootstrap resamples problems, not tokens, and recomputes ratio-of-sums on each replicate. Suppressed ratios get `null` with a reason.
- Mann-Whitney: the exact enumeration gives 1/21 one-sided for 2 vs 5 and 2/45 two-sided for 2 vs 8. Ties count ½.
- Clean-Gold integrity (no `<<`/`>>`, no `####` in Plain, True-Math gold preserved) holds on all 640 bundled problems (test passes).
- The Random-K sampler excludes the union of both seeds' survivors, matches the per-layer counts, and samples norm-matched picks without replacement inside each draw.

## Re-review, 2026-12-21 (`d0e0b9c`)

Delta reviewed: `git diff 87474e3..d0e0b9c`, excluding this file. Tests in the same CPU environment as above: `pytest tests/test_phase_d_contracts.py tests/test_rewire_module.py` gives **47 passed** (3 new: collapsed-control flag, `448/64` split + `full_order` parity, and the Stage 2c freeze-step loop on a toy model).

**Not yet green: one new launch blocker (below), a ~5-line fix.** Everything else from this review is resolved. Once the blocker is fixed, Stages 2 and 3 are clear to launch from this review's side.

### New P0: the FP32 forward-KL check `≥ −1e-7` fails on correct inputs, so Stage 1 aborts

Removing `clamp_min(0)` and asserting `k_t ≥ −1e-7` is what spec §2.2 asks for. But KL is still computed in FP32 as `−Σ p·log q − H(p)` over the 151,936-token vocabulary, and that difference of two O(1) sums has roundoff of order 1e-7 to 1e-6. Whenever the teacher and the model are close, which is the case for the many tokens where `distill-r2` already matches Dense, the computed KL comes out below −1e-7 even though the true KL is positive.

Evidence: CPU check on 400 × 151,936 random logits with small perturbations (scales 3–15, noise 1e-4–1e-2). The FP32 form gives a minimum between −1.4e-7 and −1.4e-6, with 1–120 of 400 tokens below −1e-7 in every setting. The same quantity in FP64, `Σ p·(log p − log q)`, has a minimum ≥ +7e-15 in every setting. Over ~28k stream tokens, Stage 1 will almost certainly raise in `compute_paired_forward_kl_per_token`. That block runs last, and `ce_decomp_summary.json` is written only after it, so the summary for the SFT arms is lost too (their `.npz` files survive). The same assertion sits in Stage 3's GRPO eval, inside `_train_frozen_mask_grpo_distill`. There it raises before the caller saves the trained weights.

Fix (leave the tolerance alone): compute the per-token KL in FP64 from the FP32 logits, as `lp_d = log_softmax(t_logits.double())`, `k = (lp_d.exp() * (lp_d - log_softmax(x_logits.double()))).sum(-1)`, at all four sites (Stage 1 base/sparse, Stage 3 eval base/sparse). That needs ~0.5 GB extra per item on an A100. Add a CPU test that feeds near-identical distributions and checks no false trip. Also write `ce_decomp_summary.json` before raising on any invariant.

[Stage 1 KL](https://github.com/mahadikprasad15/spar-pilot/blob/d0e0b9c/scripts/run_phase_d_ce_decomp.py#L164-L188) · [Stage 3 GRPO eval](https://github.com/mahadikprasad15/spar-pilot/blob/d0e0b9c/scripts/run_phase_d_random_k.py#L313-L336)

### Disposition of the earlier findings

| Finding | Disposition |
| --- | --- |
| P0 2c freeze-step crash | Resolved. `rm.set_gate(model, None)` comes before `ce_before`. The loop is extracted into `_run_sparse_l0_loop`, and a toy-model test runs it through `freeze_step`. |
| P1 GRPO trains on `val128` | Resolved. `--include-grpo` needs `--grpo-train-stream`, refuses the same path or any shared ID, trains on the train stream and evaluates on the `val128` stream only. Per-draw `complete.json` and saved weights. |
| P1 2b recipe parity | Resolved. Reads `sft.optimizer_settings()` (β2 0.999, constant LR 1e-4, clip 1.0). The Raw-Gold reproduction gate (`|ΔCE − 0.3951| ≤ 0.002`, now in the spec) runs before both clean variants. |
| P2 data order | Resolved. `sp.full_order` (gold epoch 1, then `Random(42 + e − 1)`) drives 2b, 2c and Stage 3. The same `step_batches` are shared by every Arm B and Arm C run in a regime, and `batch_order_source` is recorded. An invalid `order.json` now raises. Pass `--order-json-gold` on the Pod. Without it, the `Random(42)` fallback reproduces gold's order only if the sealed `gold_order_reconstruction` reads `matches`. |
| P2 invariants / silent skips | Resolved. Preflight checks packages, transformers < 5 and every input path. Stage 1 raises on missing inputs (unless `--allow-skip`) and on the dense-gain and 0.526 checks. 2c raises on hardening drift and records `nz_in_target_band`. |
| P2 responses / save-before-eval / config | Resolved. `responses.jsonl` comes out of every greedy eval. Weights and `config.json` are written right after training in 2b, 2c and Stage 3. Score invariants are flags, and Stage 3 exits 2 at the end if any fired. |
| P2 time budget | Resolved. `--stages arm_b` writes `timing_projection.json` from the first Arm B run (train + eval), and `--max-projected-hours` stops cleanly. |
| Smaller (4) | Resolved: GRPO resume, 2a closing chosen on `train-512`, EOS appended only when the raw item has it, `nearest_fallback_count` recorded separately. |

### Notes (not blocking)

- Stage 1's `|ΔCE_dense − logged| < 1e-4` compares against `0.3951` and `0.1777`, which are rounded to 4 decimals. Rounding alone can use half the tolerance. The check writes the summary before raising, so a failure is a stop-and-report, not lost work. Still, take the unrounded value from the Phase B summary JSON rather than read too much into a 6e-5 miss.
- 2c raises on hardening drift *after* writing `complete.json`, so a rerun skips the arm and doesn't raise again. Look at the first run's exit code.
- Suggested Pod order: Stage 1 (after the fix) → 2a/2b (the reproduction gate must pass) → 2c → Stage 3 with `--stages arm_b`, read `timing_projection.json`, then `--stages primary,lr_probe`.
