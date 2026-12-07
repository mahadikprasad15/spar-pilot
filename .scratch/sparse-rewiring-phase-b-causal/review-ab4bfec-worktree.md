# Phase B Run 1 causal suite review (working tree at `ab4bfec`)

Reviewed `scripts/run_phase_b_causal_suite.py` and `tests/test_phase_b_causal_suite.py` against [the spec](spec.md) and [the design](design.md). Both files are untracked at the time of review (HEAD `ab4bfec`). Scope: launch-blocking bugs and scientific-intent problems only. **Hold the A100 run until findings 1 and 2 are fixed.** Findings 3 and 4 are cheap and should land in the same change.

Checked against `pilot_eval/rewire_module.py`, `pilot_eval/c_attribution_generation.py` (`greedy`, `score`) and the lens loading in `notebooks/decode_down_proj.py` / `notebooks/phase_a2_dense_comparison.py`.

## P1 — A partial B2/B3 file is treated as a completed stage on resume (contract 6)

B2 writes `b2_sparse_ablations.json` after every arm, and B3 does the same after every Dense arm. The skip predicate for both stages is only `force or not path.is_file()`. After a crash between arms the file exists, so a rerun without `--force` skips the whole stage. The remaining arms are never evaluated and nothing reports it. The end-to-end test resumes only from completed files, so it cannot catch this.

Evidence: code inspection, plus a CPU check of the exact predicate copied from `run_suite` with a one-arm B2 file in place: the stage is not rerun. The real `run_suite` was not executed here (no `pilot_eval`/model in the review environment).

Fix: write `"complete": true` only in the final stage write and skip a stage only when that flag is set. On resume, load the partial file and skip only the arms already present. Add a test that interrupts B2 after one arm and checks the rerun evaluates the other arms.

[B2 predicate](../../scripts/run_phase_b_causal_suite.py#L1080) · [B2 per-arm write](../../scripts/run_phase_b_causal_suite.py#L1156) · [B3 predicate](../../scripts/run_phase_b_causal_suite.py#L1166) · [B3 per-arm write](../../scripts/run_phase_b_causal_suite.py#L1232)

## P1 — B3 control sets can overlap the aligned set (contract 4)

`exact_sparse_control` is chosen with only `sparse_set` excluded, and `aligned_25` / `control_25` are chosen without excluding it. Phase A2 places sparse survivors at Dense ranks #1, #2, #8, …, so the same-layer nearest-energy neighbour of a survivor is likely to be in the Dense Top-200 and can be selected into `aligned_25`. Then `knockout_sparse_plus_control25` knocks out aligned neurons, which shrinks the aligned-vs-control contrast B3 exists to measure. `_to_layer_dict` also keeps duplicates, so `n_knocked_out` can overcount relative to the neurons actually clamped.

Evidence: reproduced on CPU with `build_energy_matched_dense_knockout` (4 layers × 300 neurons, three sparse survivors at the top of Dense energy, each with a high-energy, sparse-aligned same-layer neighbour): `exact_sparse_control ∩ aligned_25 = {(1, 11), (2, 21), (3, 31)}`. The unit test checks four of the six pairs; both unchecked pairs involve `exact_sparse_control`.

Fix: build `control_exact` first and add it to the exclusion set for `aligned_25` and `control_25`. Assert all six pairs are disjoint in the builder and in the test, and count `n_knocked_out` from distinct `(layer, idx)`.

[Aligned/control selection](../../scripts/run_phase_b_causal_suite.py#L893) · [Exact control selection](../../scripts/run_phase_b_causal_suite.py#L904) · [Test pairs](../../tests/test_phase_b_causal_suite.py#L251)

## P2 — B1 temporal correlations include the repeated prompt boilerplate

`flat_mat` stacks every position, prompt included, across 128 items whose chat template and system prompt are identical. Rewiring is active on those tokens, so any two neurons that respond to the same boilerplate positions correlate strongly without saying anything about co-firing during reasoning, which is what the spec's twin comparison tests. Code-inspected.

Fix: compute `temporal_corr_matrix` on answer positions only (keep the answer mask with each item's `item_delta`). The all-token matrix can stay as a secondary output.

[Flat matrix](../../scripts/run_phase_b_causal_suite.py#L635) · [Correlation input](../../scripts/run_phase_b_causal_suite.py#L1040)

## P2 — Verify that "intact" Dense reproduces the trained adapter

`parse_lora_adapter` silently skips any key that does not match the layer regex (`lm_head`, `embed_tokens`, `modules_to_save`). If any of the four adapters trained such a module, `intact` is a different model from the trained one, and every B3/B4 delta has the wrong baseline. Code-inspected; the sl-0 adapter files were not available to check.

Fix: raise on any unparsed key containing `lora_`. Before trusting the knockout deltas, compare B3 `intact` CE and accuracy with the sealed Dense numbers.

[Key parsing](../../scripts/run_phase_b_causal_suite.py#L359)

## Checked and correct

- `pre_activations` adds `z * read_change`, so `z_j → 0` is an exact revert and `rm.off` is the true base; B1's Δa capture is correct.
- Zeroing `lora_B` row `j` on `gate_proj` and `up_proj` is the correct Dense analogue; hooks fire under `rm.off`; base weights are untouched.
- `raw["J"]` with `J @ v` matches the orientation verified in `decode_down_proj.py` and used in Phase A2.
- The read-energy shortcut equals the row norms squared of the scaled `BA`.
- CE weighting matches `completion_loss`; `cg.score`'s `reward` scores capped responses as 0.
- B4 PR/d90/d95 and the pre-norm `layers[-1]` hook are correct.

## Re-review, 2026-12-07 (working tree, still untracked at `ab4bfec`)

All four findings are addressed. **The suite is clear for the A100 run from this review's side.** The 8 tests in `tests/test_phase_b_causal_suite.py` passed in a separate CPU environment (Linux, torch 2.15 CPU wheel, current transformers), not only on the original Mac.

| Finding | Disposition |
| --- | --- |
| P1 Partial B2/B3 file treated as complete | Resolved. Every stage writes `complete: false` until its final write, the skip check requires `complete: true`, and B2/B3 reload a partial file and skip only finished arms. The end-to-end test writes a one-arm partial B2, reruns without `--force`, and checks the kept arm plus all four arms and `complete: true`. |
| P1 B3 control sets overlap | Resolved. `exact_sparse_control` is built first and excluded from the aligned and control-25 pools; the builder raises if any of the six pairs overlap; `_to_layer_dict` deduplicates, so `n_knocked_out` counts distinct neurons. The reproduction from this review now gives empty intersections, and the test covers all six pairs on the same adversarial layout. |
| P2 B1 correlations include prompt boilerplate | Resolved. The correlation matrix is built from answer positions only and labelled `positions: answer_tokens_only`. Not covered by a dedicated test; checked by inspection. |
| P2 Intact Dense may differ from the trained adapter | Resolved in code. `parse_lora_adapter` refuses unrecognized weight keys and `modules_to_save`, with a test. Still to do on the Pod: compare B3 `intact` CE and accuracy with the sealed Dense numbers before reading knockout deltas. |
