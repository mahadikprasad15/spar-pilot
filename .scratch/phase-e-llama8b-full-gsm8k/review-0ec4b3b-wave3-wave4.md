# Review of `0ec4b3b`: Wave 4 matched controls and Wave 3 B1/B2 causal suite

Date: 2026-12-25. Scope: critical errors, wrong results and silent failures only.

**Verdict: Wave 4 Gold controls have no blocker. Fix P1-1 to P1-4 before running Wave 3.** The ablation arithmetic is exact, but some Wave 3 measurements answer a different question from the intended one, or go missing while the run reports "complete".

Checked on CPU with tiny models, real PEFT 0.18.0 and a fake vLLM engine. Nothing ran on a GPU, real vLLM, the real weights or tokenizer, and the real `survivors.json` files were not available. No code was changed. "Read" below means found by reading the code; everything else was reproduced.

## P1: fix before Wave 3

### P1-1. The phrasing audit measures line breaks as well as phrasing

`_gold_in_final_paragraph` (`pilot_eval/phase_e_common.py`) splits on blank lines. With no blank line, the "final paragraph" is the whole response.

- Of the 1,319 GSM8K test reference solutions, 2 contain a blank line. After replacing each final answer with a wrong number, the audit still credited 1,314 of 1,319. Real Gold model outputs were not checked, but they are trained on this style.
- One wrong answer with the gold number in an earlier step was not credited with blank lines, and was credited with the same words and single newlines.
- Hard-RFT `L30 #1457` is decoded as a newline neuron. If ablating it changes blank lines to single newlines, the metric can move with no change in any answer. Whether it does so is unknown.

Fix: use a region that does not depend on blank lines (for example the last sentence), and report the number of blank lines per variant.

### P1-2. B1 mislabels answer tokens on both rollout banks

`_join_responses_with_prompts` (`scripts/run_phase_e_analyze.py`) returns items without `gold`, so `classify_extended_response_tokens` falls back to the last number.

For "Cynthia will spend $16 after 60 days", gold 16:

| Token | With gold | Without gold (what B1 does) |
|---|---|---|
| `16` | `final_answer_number` | `intermediate_digits` |
| `60` | `post_answer_trailing_numbers` | `final_answer_number` |

Only the per-role breakdown is affected, not the overall averages. `regime_val` keeps its gold answer.

Fix: pass `gold` through. MATH-500 answers are not always numbers and need their own rule.

### P1-3. Missing inputs are sealed as complete

- B1 with no rollout files ran on `regime_val` only, gave no GSM8K-vs-MATH ratios and wrote `complete: True`.
- B1 with no lens audit left every sign blank. The audit is not in the unit identity, so after it was added a rerun skipped and the signs stayed blank.
- B2 with no `math500_test.jsonl` finished with `complete: True` and no MATH-500 results.

Fix: raise when a required input is missing, unless a flag such as `--skip-math500` asks for it, and add the lens audit hash to the B1 identity.

### P1-4. Ablation groups shrink under an unchanged name

`build_b2_ablation_plan` drops listed neurons that are not survivors. With one core neuron missing, `ablate_shared_core5` held 4. A Gold s42 survivor list with no match gave an empty plan. `test_34` uses hand-typed survivor lists and has none for `hard_rft` s43 or `k2` s43.

Fix: raise on any missing neuron, or name and record the reduced group, and check the presets against the real survivor files.

## P2: limits on interpretation

- **B1's shift is not a neuron's own edit.** It compares the whole model rewired with the whole model off. A later survivor whose own LoRA row was zero still showed a mean shift of 0.0138, caused by the earlier layer, and was labelled `promotes`. The label appeared at a sign coherence of 0.20. Treat it as a hypothesis for B2 to test.
- **A MATH-500 "rescue" needs a comparison.** Removing any part of the edit may move the model towards base (43.8%, against 31.8% for Gold s42). `--plan-mode preset+loo` compares the suspects with the other single neurons.
- **Multiple tests.** The presets give up to 28 variants with 3 p-values each. At p < 0.05, about 4 of 84 pass with no real effect.
- **Missing p-values.** SPEC 4.9 promises paired McNemar p-values against unablated and base. The code gives only those against unablated.

## P2: engineering

- **`test_32` fails when PEFT is installed:** 34 passed, 1 failed. `TinyCausalLM` has no `prepare_inputs_for_generation`. Without PEFT the test takes an algebra-only path with no message and no BF16 check.
- **`ensure_unit_present_from_mirror` trusts unsealed units.** A mirror folder with a truncated file and no `complete.json` was restored as present. A seed that fails its health gate is also mirrored without a seal, so later stages could use it (read).
- **Fresh Pod:** of the Wave 3 and 4 steps, none downloads the base model; only `run_phase_e_prepare_data.py` does. They stop at model loading if `/root/models` was wiped (read).

## Checked and fine

- Ablated adapters through real PEFT and a small HF Llama match the intended ablation: error 0 in FP32, and 0.002 in BF16 against an effect of 0.36. Re-export gives the same SHA-256.
- B2 repeated no evaluations on relaunch, or on an empty local disk with a full mirror.
- A control trained after another control is identical to the same control on a fresh model (largest parameter difference 0). Both seeds' survivors are excluded from random draws (read).
- The Gold identity fields are unchanged in the diff (read). `test_29` does not test this: it hashes a hand-written dictionary, not the one the script builds.

## Earlier review: `aeacb12` (2026-12-24)

That review was delivered in chat only. Its five launch blockers were: Hard-RFT steps lacked the gate override; an unhealthy s42 did not stop s43, and a lambda retry was not checked; a model with no surviving neurons was graded `excellent`; a `--target-k` rerun overwrote the baseline seeds; and a fresh Pod failed on missing inputs while `dense_kl` reported a skip as success. `fe5bdfe` has code for all five. Those fixes were read, not rerun.
