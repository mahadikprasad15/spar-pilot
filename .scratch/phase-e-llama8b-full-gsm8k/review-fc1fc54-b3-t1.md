# Phase E review of B3 attribution and T1 geometry

2026-12-28 · Working tree on top of `fc1fc54` · Serious correctness and silent failure risks only

**Hold the B3 and T1 launch until P1-1 through P1-4 are fixed.** Two CPU fixtures demonstrated incorrect measurements. Code inspection identified two ways a partial restore or rerun could silently invalidate the reports. Production impact remains unknown.

The two scripts were untracked during review. Their SHA-256 hashes identify the reviewed versions.

| Script under `scripts/` | SHA-256 |
| --- | --- |
| `run_phase_e_b3_loss_attribution.py` | `3252c859158b6db4893c97e7d0f956e2cc463a24c8f1c2a5c2eb1d0da0ad7ed1` |
| `run_phase_e_t1_geometry_audit.py` | `e42b4992829e60d645aaa32df187a1d1778888c2398b4b33c4f476dba56920b6` |

## P1 findings

### P1-1. B3 bootstrap draws keep the original token count

**Reproduced on CPU.** In `scripts/run_phase_e_b3_loss_attribution.py` lines 250–258, 286–288 and 465–488, `_bootstrap_weighted_ci` resamples question sums but divides every draw by the original bank size in tokens. This affects overall and weighted role and position intervals. The point estimates use the original sample and are unaffected by this bug.

Two questions with one and nine valid tokens each have an effect of +1 per token. With 2,000 draws from NumPy’s default generator seeded at 42, the helper returned **[0.2, 1.8]**. Every resampled mean should equal 1.

Resample each question’s valid token count with its loss sum. For a bucket’s contribution to the whole bank, divide the resampled bucket sum by the resampled count across **all** roles. Test that the constant-effect interval is [1, 1] and that mutually exclusive role contributions sum to the overall effect in each draw.

### P1-2. Capped rollouts acquire an artificial stop target

**Reproduced on CPU.** `scripts/run_phase_e_vllm_eval.py` lines 166–174 and 210–223 record whether generation hit its cap. B3 calls `_join_responses_with_prompts` on both rollout banks at lines 679–691. That helper in `scripts/run_phase_e_analyze.py` lines 385–391 appends EOT without checking the cap flag.

A fixture with `capped=True`, prompt [1] and completion [2, 3] produced labels [-100, 2, 3, 128009]. When the added token fits, B3 scores a stop the model never emitted. This can change overall CE, the final 16 tokens and the `eos_eot` comparison for L27 #5147. The number of affected real rollouts is unknown.

Preserve the termination reason and exclude artificial stops from observed targets. Test capped and naturally terminated completions separately, including a case at the sequence limit. Check both rollout banks and distinguish prior cached results built with the old join.

### P1-3. Missing models can pass as a complete run

**Code inspection.** `ensure_unit_present_from_mirror` in `pilot_eval/phase_e_common.py` lines 2122–2156 can return false. B3 ignores that result, skips missing fits and controls, and writes requested seeds alongside `complete: true` even if no models remain (lines 650–668, 756–804 and 853–881). T1 also skips missing inputs and writes a fixed report path (lines 348–394 and 485–500). A partial rerun can replace a complete mirrored report.

Compare the requested fits, controls and banks with the actual inventory before publishing. Fail on missing required inputs, report optional omissions explicitly and preserve the last complete report. Test an empty local disk with one missing mirrored seed and then one missing requested control. Neither run should publish success or replace a valid report.

### P1-4. T1 can combine activation shifts with the wrong write vectors

**Code inspection.** B3 saves ordered `survivor_ids` in its trace at line 549. `compute_active_write_pr_from_trace` in `scripts/run_phase_e_t1_geometry_audit.py` lines 267–276 and the file scan at lines 464–480 use the current sorted survivors without checking those IDs. Equal neuron counts allow the matrix product to succeed even when a column refers to a different neuron. The resulting participation ratio can look plausible.

Bind each trace to its ordered IDs, checkpoint and bank hashes. Select verified traces from the intended B3 run. Test a same-width trace with one changed ID, a permutation and a changed checkpoint with unchanged IDs. Reject mismatches before computing or publishing geometry.

## Verification limits

All 46 Phase E CPU contract tests passed and `bash -n scripts/run_phase_e_track.sh` passed. Test 32 used its algebraic fallback because PEFT was unavailable. The wider suite stopped during collection with 26 errors and 12 skips. No GPU run or production artifact audit was performed. These findings were open at review time.
