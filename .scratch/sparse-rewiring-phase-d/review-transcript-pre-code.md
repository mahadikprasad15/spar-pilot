# Phase D suite: pre-review from the session transcript (code not yet available)

> **Superseded** by [the code review of `87474e3`](../phase-d-controls-and-clean-gold/review-87474e3.md), which reviews the pushed Phase D code.

**Status: this is not a code review.** The Phase D files (`pilot_eval/phase_d_common.py`, `scripts/run_phase_d_ce_decomp.py`, `scripts/run_phase_d_clean_gold.py`, `scripts/run_phase_d_random_k.py`, `tests/test_phase_d_contracts.py`) are not on any branch of `origin` as of 2026-12-20. They are uncommitted in the Mac working copy (`~/.gemini/antigravity/scratch/spar-pilot`). This note reviews only what the session transcript claims, checked against the sealed Phase A–C code on `sparse-rewiring/offline-grpo` (`acb3bfd`). Scope: launch-blocking problems and problems with scientific intent only.

**Hold the A100 run until the Phase D files are pushed and reviewed, and until finding 1 is decided.** Findings 2 and 3 should be settled at the same time, because they decide which Stage 3 comparisons can say anything at all.

## P1: Random-K controls and Stage 2c train under different numerics from the sparse runs they are compared against

According to the transcript, Stage 3 Random-K draws and Stage 2c Sparse L0 train through `HybridRewireMLP` (BF16 frozen backbone, FP32 `rewire_*` params) and are evaluated in strict FP32. The sealed sparse runs that these controls are measured against trained entirely in FP32. The training loop refuses anything else:

[`rewire_training.py`](https://github.com/mahadikprasad15/spar-pilot/blob/acb3bfd/pilot_eval/rewire_training.py#L247): `if not all(p.dtype == torch.float32 for p in model.parameters()): raise ValueError('Every model and rewire weight must be FP32.')`

Stage 3 asks whether the trained K is better than a random K of the same size. If the two arms differ in both the neuron set and the forward/backward numerics during training, a gap between them cannot be attributed to the neuron set. As described, "Gate 0 Precision Bridge" evaluates a frozen Gold s43 12-neuron model under both precisions. That only bridges evaluation numerics. It says nothing about whether 1,024 steps of BF16-backbone gradients reach the same place as FP32 gradients, and with K = 12 to 19 read vectors that is not obvious.

Evidence: the sealed guard above, plus the transcript's description of Stages 2c and 3. Not run.

Fix options, which need a decision from you (the precision policy is not in any spec or ADR): (a) train the controls in strict FP32 like the sealed runs and accept the slower runtime, or (b) keep the hybrid setup but add a training-level bridge: retrain the real Gold s43 12-neuron set with `HybridRewireMLP` under the same recipe, and require that it reproduces the sealed s43 CE and accuracy within a tolerance written down before the run. The comparison then becomes hybrid-trained real K vs hybrid-trained random K.

## P1: Controls get a different training recipe (early stopping, tuned LR) from the sparse runs

The transcript lists "epoch val-CE early stopping" and a "Gate 1 LR sanity probe (1e-3 / 3e-3 / 1e-2)" for the Random-K draws. The sealed sparse runs follow a fixed plan of 1,024 steps with no checkpoint selection (`rewire_training.py` docstring: "all 1,024 steps match the frozen plan identically"). Two problems:

1. **Unequal recipe.** Picking each control's best epoch and LR, while the real arm gets a fixed schedule, gives the controls extra degrees of freedom. That biases the test against the real K.
2. **Possible leakage.** If the early-stopping "val" split is `val128`, and Stage 1 decomposition and the reported metrics also use `val128`, the controls are selected on the evaluation set.

Check once the code is visible: which split drives early stopping and LR selection, and whether the same split is used to report the result. Fix: give the controls the same fixed schedule, read LR and step count as the real arm (and the real arm's read LR if reads-only training differs), or select on a held-out slice of `train-512` that no reported metric touches.

## P2: Two of the three planned Mann-Whitney comparisons cannot reach p < 0.05 by construction

The test reports an exact `p = 1/21 = 0.047619`. That is the smallest one-sided p for n₁ = 2 (seeds s42, s43) against n₂ = 5 draws, C(7,2) = 21. So the `layer_matched` M = 5 comparison is significant only when the two real seeds beat all five draws.

For the other planned comparisons the smallest possible p is:

| Comparison | n₁ vs n₂ | Smallest one-sided p |
| --- | --- | --- |
| `layer_matched`, Gold or k=2 | 2 vs 5 | 1/21 ≈ 0.048 |
| `layer_norm_matched`, Gold or k=2 | 2 vs 3 | 1/10 = 0.10 |
| `--include-grpo` (one trained 4n model) | 1 vs 3 | 1/4 = 0.25 |

The `layer_norm_matched` and GRPO arms spend GPU time on a test that cannot reject. Decide before the run whether they are descriptive only (then report effect sizes and ranks, not p), whether the two control families are pooled (2 vs 8 gives 1/45 ≈ 0.022), or whether M goes up. Write the choice into a spec, as AGENTS.md requires.

## P2: The new numerical component has no test that ran under pytest

The torch contract test was **skipped** (the base env's `libtorch_cpu.dylib` is broken). `HybridRewireMLP`, `SharedMaskCache` interplay and the frozen-mask gradient behaviour were checked only by ad-hoc scripts in `fastai-env`. Two of those attempts exited with code 1 before a third passed, and the transcript doesn't say what was changed in between. `tests/test_rewire_module.py` was not run either. That leaves the one component the precision argument depends on with no regression test. Fix: before the GPU run, run `pytest tests/test_phase_d_contracts.py tests/test_rewire_module.py -v` in an environment where torch imports, and confirm the torch test runs (not skips). Turn the ad-hoc checks into tests.

Smaller: `test_clean_gold_all_640_real_problems` reads the real `train-512` and `val128` files. That breaks the "unit tests run on CPU with no model download" rule only if it needs Pod paths. Check that it ships a fixture, or skips cleanly when the data is missing.

## Process: decisions made without a spec

No Phase D `spec.md` or ADR exists on any branch (searched every ref on `origin`). The transcript makes many choices AGENTS.md says to ask about: the precision policy, early stopping, the LR grid, M = 5 / 3, the sampler matching rules, the Clean-Gold cleaning rules and the `v3_ok_tm_miss == 0` gate. If the Phase D plan lives in `research-hub`, link it from `.scratch/sparse-rewiring-phase-d/` so reviews can check against it. If it doesn't exist, it should be written and approved before launch.

## Checked against the sealed code and consistent

- Stage 1's "exact full-vocab Forward KL" for `distill-r2` matches the distill-r2 objective, `KL(pi_Dense-OffGRPO || pi_theta)` (`launch-record-offgrpo-phase-c-distill-draft.yaml`, `PC-D1`). The direction is right.
- Using `training.items.json` / `evaluation.items.json` / `order.json` from the production sparse inputs matches the Phase B launcher paths.

## To review once the code is pushed

1. Findings 1 and 2: confirm or clear them against the actual code.
2. CE/KL decomposition: are all buckets taken over the same token mask and normalised by the same token count, so they really add up to the total? Are bootstrap resamples drawn at problem level, as claimed?
3. Clean-Gold: does cleaning change the token count or the alignment of the answer span used by the NLL gate? Is the "plain" variant's answer still where the scorer looks?
4. The Random-K sampler: is it seeded independently of the real mask, does it exclude the real survivors, and does `layer_norm_matched` match on the same norm the real selection used?
5. Resume: per-draw `complete.json` is written only after evaluation finishes. This is the same bug class as Phase B's P1.
6. Every run writes the config file and JSONL responses AGENTS.md requires.
