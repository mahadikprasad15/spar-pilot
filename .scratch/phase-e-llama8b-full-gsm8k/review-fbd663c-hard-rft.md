# Review of `fbd663c`: Hard-Filtered RFT, and the fixes in `f5a8753`

Date: 2026-12-23. Scope: critical errors, wrong results and silent failures only.

**Verdict: the hard-RFT code path works, but fix P1-1 and P1-2 before spending GPU time, and settle the gate (P1-3) before looking at the result.** P1-4 is in the Gold/k=2 lens stage and does not block the hard-RFT scout.

Checked on CPU with a fake vLLM and a fake tokenizer. Nothing ran on a GPU, real vLLM or the real model, and dense training was not run on hard-RFT data.

## P1

### P1-1. The rollouts are thrown away (repeat: "Save responses before any check that can abort"; AGENTS.md "saves all responses as JSONL")

The run generates 59,784 answers (7,473 prompts x 8) and keeps only the selected one per kept prompt. For dropped prompts not even the per-prompt score is saved, only a histogram.

- The file's docstring offers `--save-raw-rollouts`. That flag does not exist: `error: unrecognized arguments`.
- Nothing is written until every train and val prompt is finished, and the minimum-yield checks raise before the first write. A crash or a low yield loses all the generation. The k=2 yield check in `run_phase_e_prepare_data.py` has the same order.
- Without the rollouts, P1-2 cannot be measured, and no other cutoff can be tried without regenerating.

Fix: write every answer, token count, extracted number and correct flag per chunk, before any check.

### P1-2. The filter can mistake wording for difficulty (new)

True-Math reads the last number in the final paragraph when there is no `####` or `\boxed`. The Step 0 probe found neither marker used by this base model (`hash4 = 0.0%`, `latex = 0.0%`), so this fallback should decide nearly every rollout.

Reproduced with the real selector, gold answer 18:

| Eight correct answers | Result |
|---|---|
| All end "So Janet makes $18 every day." | 8/8, dropped as easy (as intended) |
| One of them ends "Janet makes $18 from the 9 eggs." | 7/8, **kept as frontier** |
| All end "Janet makes $18 from the 9 eggs." | 0/8, **dropped as unsolved** |

- The filter acts exactly on the boundary between 7/8 and 8/8, so one misread answer changes the decision.
- The kept targets are by construction the ones this scorer can read, and the same scorer measures test accuracy. A gain could partly be the model learning to put the answer last.
- How often this happens on real rollouts is unknown.

Fix: save the rollouts, hand-check a sample of 7/8 and 0/8 prompts, and report how many "wrong" answers contain the gold number in the final paragraph. Apply the same check to test-set fixes.

### P1-3. The gate will often say GO when nothing improved (new; needs a decision)

`AUTO_GO` fires at +1.0 pp **or** p < 0.05, so +1.0 pp passes with no significance needed. Exact binomial calculation, assuming no real effect on 1,319 questions:

| Questions whose correctness changes | Chance of AUTO_GO | At least one GO in two independent tries |
|---|---|---|
| 100 | 10% | 18% |
| 200 | 18% | 33% |
| 300 | 23% | 40% |

- The rule comes from SPEC 4.5, written for k=2. Hard-RFT is now a second recipe tried against the same test set. The two tries share a baseline and test set, so the last column is approximate.
- SPEC.md and DESIGN.md do not mention hard-RFT: G=8, the 1 to 7 cutoffs, 3 epochs and the gate are all unspecified. AGENTS.md says to ask about such decisions.

Options: require p < 0.05 for GO and treat +1.0 pp alone as BORDERLINE; or choose between recipes on held-out training questions and use test-1319 once. This was not changed here.

### P1-4. The new lens orientation check always crashes, and would fail once it runs (repeat: lines 55 and 73)

`verify_lens_orientation_with_model` gives the BF16 layer FP32 position embeddings.

- Reproduced on a BF16 Llama layer: `RuntimeError: Expected query, key, and value to have the same dtype`. The analyzer loads the model in BF16, so the Gold and k=2 lens stages stop here.
- With the types matched, a **correct** lens scored cosine 0.12 and was rejected, against 1.00 in FP32. The test nudge is smaller than BF16 can represent: only 7% of coordinates changed at width 4,096.
- Test 16 passes because it tests `verify_lens_orientation_against_true_j`, which production never calls.

Fix: copy the layer to FP32 for this check, and test the function that production uses.

## P2

1. **Hard-RFT versus k=2 is not a like-for-like comparison.** Hard-RFT uses fewer examples and 3 epochs instead of 2. A difference cannot be credited to filtering without a control: the same number of random solvable prompts with the same training budget.
2. **The track stops at dense.** Sparse training and controls reject `--regime hard_rft`, so an `AUTO_GO` has no next step yet.

## Checked and sound

- Hard-RFT data prep, relaunch, gate and behaviour analysis ran end to end on the real GSM8K questions with a fake model. Kept prompts all scored 1 to 7, and train and val stayed in their own pools.
- The first correct, uncapped answer is chosen, with no preference for length. Each prompt counts once.
- Prompts reach vLLM as token ids with a single BOS.
- Relaunching with unchanged settings reuses the finished data.
- 19 of 19 Phase E contract tests pass. The full suite was not run.

## Fixes from `review-cf18a63.md`

All five launch blockers are fixed. Rechecked: single BOS and the analyzer hand-off in the end-to-end run; recalibrated s42 no longer retrains on relaunch; an interrupted backup is no longer restored; responses are saved before the scorer-disagreement abort. `k2_full` now requires the gate, and missing random controls stop the run. The lens orientation fix is not working (P1-4).
