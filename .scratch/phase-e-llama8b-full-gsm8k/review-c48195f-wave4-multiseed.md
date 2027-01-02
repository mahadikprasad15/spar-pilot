# Phase E review of Wave 4 multi-seed controls, phrasing audit and T1 controls

2027-01-02 · Commit `c48195f` · Critical errors and bugs only

**No launch blocker found by CPU review for the three planned commands below**, provided the matching sparse runs (Hard-RFT and k=2 s44; Gold s44 to s46) are on the mirror. Two nearby command variations overwrite sealed controls or mix sample sizes. One new T1 comparison carries no information. All three findings are open.

- `--track wave4_hard_rft_controls --override-hard-rft-gate --upload-hf`
- `--track wave4_k2_controls --upload-hf`
- `--track wave4_gold_controls --control-seeds "44 45 46" --only-arm arm_b --upload-hf`

## Findings

### P1-1. Adding seeds without `--only-arm arm_b` replaces the sealed random controls

**Redraw reproduced on CPU; overwrite found by code inspection.** In `scripts/run_phase_e_train_controls.py`, line 258 excludes the survivors of every seed passed, and line 307 matches the random draws to the first seed. A longer seed list changes the candidate pool, so the same draw seed can pick other neurons. The identity hash then differs, line 413 removes the seal, and the retrained unit replaces the old one locally and on the mirror.

In a simulation with synthetic norms and seven reference neurons, excluding three more seeds changed a mean of 6.4 of 8 draws over 50 trials (minimum 1). The rate for the real norms is unknown. Passing `"44 45 46"` for all arms also matches the draws to s44 instead of s42.

Fix the reference and exclusion seeds separately from the Reset-L0 seeds, and refuse to replace a sealed control whose identity differs. Test that a longer Reset-L0 seed list leaves all eight draws and identities unchanged. Until then, always add seeds with `--only-arm arm_b`.

### P1-2. Rerunning the default Gold track after the upgrade mixes sample sizes

**Analysis reproduced on CPU; summary rewrite found by code inspection.** `scripts/run_phase_e_track.sh` line 221 passes `--control-seeds 42 43` by default, so the evaluator rewrites `math500_summary.json` with two Reset-L0 models. The GSM8K analysis scans folders and still finds all five. `scripts/run_phase_e_analyze.py` line 671 reads only the summary.

A fixture in that state, passed through `run_behavioral_abc`, gave one JSON with five GSM8K resets and a MATH-500 test of 2 vs 8, without a warning. The same can happen in other regimes if the default track is rerun after seeds are added.

Build both comparisons from one inventory of sealed units and fail if their model sets differ. Until then, do not rerun the default Gold track after the upgrade.

### P2-1. T1's Reset-L0 write comparison is fixed by construction

**Reproduced on CPU.** `controls_vs_sparse_alignment` in `scripts/run_phase_e_t1_geometry_audit.py` (from line 670) uses neuron IDs and frozen `down_proj` columns. Reset-L0 has its sparse parent's IDs, so training cannot change the result. Reset s42 vs sparse s42 gave overlap 1.0; reset s43 vs sparse s42 equalled sparse s43 vs sparse s42. `test_53` misses this because its fake resets use different neurons from their parents.

Do not report the 1.0 as recovered geometry. The Random LNM rows remain informative, as descriptions without a p-value. For Reset-L0, compare the trained reads (`Δg`, `Δu`) with its own parent's, neuron by neuron. Use matching IDs in the fixture.

## Verification limits

Run with Python 3.11, torch 2.15.0, PEFT 0.22.0 and transformers 5.27.1, which may differ from the Pod.

- Phase E contracts: 52 of 53 passed. `test_22` fails on a PEFT and mock-config mismatch, and also fails at `b91f97c`.
- Phase D contracts and the headroom probe: 21 of 21 passed.
- `bash -n scripts/run_phase_e_track.sh` passed.
- The full suite was stopped partway. It had failures in files that do not reference the changed scripts; these were not investigated.
- No GPU run was performed, and the Pod, mirror and real artifacts were not inspected.
