# Phase D test-1319 review (`sparse-rewiring/phase-d` at `6ead45c`)

Reviewed `scripts/run_phase_d_test1319_eval.py`, `scripts/analyze_test1319_behavior.py`, `scripts/run_phase_d_teacher_kl.py`, their tests, and the code they call (`phase_d_common.py`, `rewire_module.py`, `dense_lora_overlay`, `c_attribution_generation.greedy`). Scope: critical errors and silent failures only. No code was changed.

**Verdict.** No bug found in the Gold model loading, generation or scoring path, so Gold can launch, with one rule: do not relaunch after a crash or drift abort until P1-1 is fixed or checked by hand. Do not use Experiment B until P1-2 is handled, or its DAG-depth results until P1-3 is fixed. Experiment C does not cover GRPO.

Evidence is CPU only: toy models, synthetic responses, and the 1,319 GSM8K test problems from OpenAI's GitHub copy. No real checkpoint or Pod output was available here.

## P1-1: A failed run is skipped as "verified" on relaunch (reproduced)

Two routes, both in `run_phase_d_test1319_eval.main`:

- **Drift abort.** `summary.json` and `complete.json` are written before `raise RuntimeError(drift_abort)`. The next launch finds a matching identity and skips the model. Reproduced: 40/40 parity flips aborted the first launch; the second printed `SKIP (verified, n=40)` and exited 0. The bad model then enters every comparison.
- **Crash during a re-run.** The new `config.json` is written before generation, while the old `summary.json`, `responses.jsonl` and `complete.json` stay in place. Reproduced: finish at cap 512, crash at cap 1024, relaunch at cap 1024. It skipped and kept the cap-512 results under the cap-1024 identity. This needs an earlier completed result with a different identity, so a first-time Gold run is not exposed to it.

Fix: delete `complete.json` before starting a re-run; require `summary.json` and `complete.json` to carry the expected `identity_sha256` (both already store it, but `_check_resume_match` reads only `config.json`); refuse to resume a summary whose parity status is `drift_abort`.

Check existing results: for each model, `summary.json.identity_sha256` must equal `config.json.identity_sha256`, and `stage3_c150_parity.status` must not be `drift_abort`.

## P1-2: Without `--gsm8k-parquet`, Experiment B silently loses the question text (reproduced)

The fallback calls `extract_question_features(idx, "", gold)`. It exits 0 with no warning, and:

| Feature | With parquet | Fallback |
| --- | --- | --- |
| Percent questions | 183 | 0 |
| Fraction questions | 97 | 0 |
| Dollar questions | 403 | 0 |
| `proportional_rational` tier | 393 | 142 |
| `integer_multiplicative` tier | 780 | 1,016 |

The percent, fraction and word-length contrasts come out as `H = 0, p = 1`, which reads as "no effect" rather than "not measured". They also enter the BH correction and the joint regression. A mistyped parquet path takes the same route. Step counts, Experiment A and Experiment C are unaffected.

Fix: raise when the parquet (or features CSV) is missing or its path does not exist. Until then, always pass `--gsm8k-parquet`, and check that `pct_yes` has n = 183.

## P1-3: DAG depth misses dependencies through subtraction (reproduced)

`NUM_TOKEN_RE` reads the minus in `25-5` as a sign, giving `25` and `-5`. A step that subtracts an earlier result therefore loses that link. With binary minus handled (and leading-dot decimals such as `.5` parsed), depth changes on **275 of 1,319** questions (273 go up) and **162 change bucket**:

| Bucket | Current | Corrected |
| --- | --- | --- |
| 1–2 | 734 | 605 |
| 3–4 | 531 | 629 |
| 5+ | 36 | 67 |

The `5+` group nearly doubles, so the depth slices, the `dag_depth_5plus_vs_1_2` contrast and the `dep_depth` regression term are all affected. The existing test has no subtraction.

Fix: treat `-` as a sign only at the start of an expression or after an operator or `(`, and add a subtraction test.

## P2-1: GRPO is not covered by Experiment C or by `--include-gold`

- Experiment C loops over `k2` and `gold` only. With `dense_offgrpo` and `offgrpo_distill_r2_4n` present, the output has no GRPO entry (reproduced). Experiments A and B do pick them up.
- GRPO models are evaluated only with `--include-grpo-refs`; `--include-gold` alone leaves them out.
- That flag adds two dense references and one sparse model. There are no GRPO Reset-L0 or random controls in the manifest, so learned vs random cannot be tested for GRPO.

## P2-2: Intermediate-operation overlap misses common notation (reproduced on strings)

`EQ_EXPR_RE` finds nothing in `$5 * $3` or `5 \times 3`, and reads `1,200 + 300` as `200+300`. `intermediate_op_jaccard_mean` therefore depends on writing style as well as on the arithmetic. Do not interpret it until `$`, commas and `\times` are normalised.

## P2-3: Models with incomplete results are dropped without a message

`analyze_test1319_behavior.main` filters out any model whose question set differs from `base` and prints nothing about it. If a random control disappears this way, the 2-vs-8 test quietly becomes 2-vs-7. Code inspection. Fix: print the dropped names and record them in the JSON. Until then, check `models_analyzed`.

## Have these been flagged before?

| Finding | Earlier record |
| --- | --- |
| P1-1 drift abort | **Repeat pattern.** `review-87474e3.md` (Notes) flagged Stage 2c for raising after `complete.json`, so a rerun skips it. `experiment-lessons.md` also has it: "Gate resumption on the decision, not just a completed calculation". |
| P1-1 crashed re-run | **Repeat pattern and incomplete fix.** `experiment-lessons.md` line 12: "Bind measurements and resumed work to their actual inputs". `6c1e7b6` added the identity check, but it does not bind the identity to the saved results. |
| P1-2 | **Repeat pattern.** `experiment-lessons.md` line 13 already says to fail, or mark coverage incomplete, if question text cannot be read. Also the same family as the silent-skip finding in `review-87474e3.md`. |
| P1-3, P2-1, P2-2 | New. No earlier record found. |
| P2-3 | Related to the coverage lessons (`experiment-lessons.md` lines 113 and 134: compare what is present with what was expected), but this case is new. |

The review whose "items 1-5" `6c1e7b6` addresses is not in the repo, so it could not be compared.

## Checked and correct

- `--include-gold` builds 11 Gold models with paths matching what Stage 3 writes, and compares them only with `dense_gold`.
- The resume identity is unchanged between `6c1e7b6` and `6ead45c`, so k=2 results from `6c1e7b6` with the same paths and settings still match.
- Rewire restore reproduces logits exactly on a toy model, and rejects a wrong mask or a missing tensor. The LoRA overlay matches merged weights within 1e-5.
- Dense and base run with rewiring off; sealed GRPO restore resets the mask and all read weights.
- Experiment A counts, Cohen's kappa, BH adjustment and the exact 2-vs-8 test are implemented correctly.
- No critical error found in the teacher-KL script (code inspection only).

## Tests

- `tests/test_phase_d_contracts.py`, `tests/test_rewire_module.py`, `tests/test_phase_b_causal_suite.py`: **61 passed** (CPU, torch, transformers < 5, peft).
- Without torch, `test_phase_d_contracts.py` gives `10 passed, 6 skipped`, and the skipped tests include the restore and LoRA-overlay test. If the reported "10 passed" came with 6 skips, rerun it where torch is installed.
- Full suite: 1,998 passed, 80 failed, 5 errors, 26 skipped on the first run. After installing `matplotlib` and `IPython` in the test environment and rerunning the failures, 5 were left. None is in the test-1319 or Phase D tests, and none was introduced by the test-1319 commits (`22ec1ef`..`6ead45c`):

| Test | Cause |
| --- | --- |
| `test_sampling_sft_handoff_release.py::test_notebook_release_pin_matches_local_execution_sources`, `test_sampling_sft_sources.py::test_notebook_runs_all_cpu_cells_against_saved_fixture_sources` | Fail the same way at `b4ae413`, before the test-1319 work: the pinned source check rejects `pilot_eval/sampling_sft_buffered_journal.py`. Repository issue, not fixed here. |
| `test_rewire_offgrpo_launch.py::...test_full_chain_preflight_qualification_refs_train_eval_and_utime_safe_copy` | Also fails at `b4ae413`: `Found no NVIDIA driver`. It needs a GPU in this environment. |
| `test_sampling_sft_engine.py::test_precision_setup_requires_frozen_sources_and_isolates_caches`, `test_sampling_sft_ieee_diagnostic.py::test_child_and_worker_evidence_bind_environment_and_sources` | Pass when run alone at both commits. They fail only when run in a shared process with other tests. |
