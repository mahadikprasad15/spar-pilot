# Review of `cf18a63`: Phase E pipeline (Llama-3.1-8B, full GSM8K)

Date: 2026-12-23. Scope: critical errors, wrong results and silent failures only.

**Verdict: do not launch yet.** Fix P1-1 to P1-5 first. The training loops look sound. The faults are where stages meet: vLLM prompts, the evaluator-to-analyzer hand-off, and resume.

How each finding was checked is stated with it. Nothing here ran on a GPU, on vLLM itself, or on the real Llama tokenizer (huggingface.co is blocked in the review environment).

## P1: fix before launch

### P1-1. Every vLLM prompt gets two `<|begin_of_text|>` tokens (new)

`render_llama3_prompt` returns text that already starts with BOS. `run_phase_e_prepare_data.py` (`llm_engine.generate(prompts, sp)`) and `run_phase_e_vllm_eval.py` (both `llm.generate(prompts, ...)` calls) pass that text to vLLM. vLLM then calls `tokenizer.encode(prompt)` with special tokens on, and Llama-3.1's tokenizer adds BOS again.

- Checked: vLLM source at v0.10.2, v0.11.0 to v0.11.2, v0.12.0, v0.13.0 to v0.16.0 turns special tokens off only for Whisper. A tokenizer with a BOS post-processor returned `[128000, 128000, ...]` for this input, and `[128000, ...]` with `add_special_tokens=False`.
- Training and the PyTorch side of the parity gate use one BOS. So the models are trained on one format and tested on another, the k=2 targets are sampled from the double-BOS prompt, and the parity gate compares two different inputs.
- SPEC 1.2 forbids double BOS. The contract test covers `tokenize_llama3_sft_item` only, never what vLLM receives.
- The Step 0 probe (`b1cf2a6`) has the same call. Its 77.03% baseline and 89.03% pass@2 were therefore probably measured with double BOS. The size of the effect is unknown.

Fix: tokenize with `add_special_tokens=False`, pass `{"prompt_token_ids": ids}`, and assert on `out.prompt_token_ids[:2]` after generation. Then re-measure the baseline.

### P1-2. Experiments A, B and C crash on every Phase E evaluation (repeat: "Test every real JSON input schema")

The evaluator drops `per_item` from `summary.json` (`summary_out = {k: v for ... if k != "per_item"}`). `analyze_test1319_behavior.load_model_records` builds its question list only from `summary["per_item"]`, so it finds zero questions.

- Reproduced with 14 fake models over the 1,319 real questions: `IndexError: index -1 is out of bounds for axis 0 with size 0`. Adding `per_item` to the same fixture made it finish with 14 models.
- `--track gold` stops there, so the lens stage never runs. `--track k2_gate` hides the crash with `|| true`.

Fix: keep `per_item` in `summary.json`, or have the loader use the flags already stored in `responses.jsonl`. Test evaluator output through the real analyzer. Finished GPU evaluations could be repaired without rerunning them.

### P1-3. Relaunching after a lambda recalibration retrains and overwrites sparse s42 (repeat: lines 12 and 59 family)

The recalibrated s42 is saved in the same folder as attempt 1. On relaunch the script starts again from `lambda_init`, sees a different identity, deletes the completion marker and retrains.

- Reproduced through `main()` with a stubbed training loop. Launch 1 trained s42 at 6e-4, s42 at 1.2e-3 and s43. Launch 2 trained s42 at 6e-4 and at 1.2e-3 again.
- The driver reruns every earlier stage on relaunch, so this fires after any later failure, including P1-2.
- Inferred, not observed: if the GPU rerun selects different neurons, the control masks change and all controls retrain too.

Fix: read `lambda_calibration.json` first, or keep each attempt in its own folder.

### P1-4. More than five scorer disagreements discards the model's responses and stops the sweep (new)

`_eval_gsm8k_vllm` raises when `v3_ok_tm_miss > 5`, before `responses.jsonl` is written.

- Reproduced with stubbed scoring: the run aborted with no files saved.
- Greedy decoding will probably fail the same way on relaunch, so one unusual control can block all later models. The IDs in the error are the only evidence left.

Fix: save responses and scores first, then fail the check without marking the unit complete. Keep the limit of 5.

### P1-5. A half-copied backup is restored as "verified" (repeat: lines 65 and 113)

`mirror_dir_bytes` copies in alphabetical order, so `complete.json` arrives before the weights, `summary.json` and `lora_export/`. `is_unit_complete` reads only the marker.

- Reproduced: the copy was interrupted after two files. A fresh machine restored `config.json` and `complete.json`, and `restore_from_mirror_if_needed` returned `True`.
- Reruns are exposed too, because the old marker in the mirror is not removed first.

Fix: remove the mirror's marker, copy everything else, copy the marker last, and check expected files and hashes on restore.

## P2: wrong or misleading in specific cases

1. **The lens orientation check cannot detect a transposed lens, and its limit was lowered (new).** It uses the trace, which is the same for `J` and `J.T`. Reproduced: both score 0.745577 and pass. SPEC 4.6 asks for a `J @ v` versus `J.T @ v` comparison with `cos > 0.5`; the code passes at 0.25. AGENTS.md forbids changing acceptance numbers.
2. **`k2_full` ignores the gate (repeat: line 59).** With `track2_gate.json` set to `NO_GO`, `--mode k2_full` ran and returned 0. No `k2_full` step reads the gate file.
3. **Missing random controls are skipped silently (repeat: line 65).** With one of eight draws present, evaluation returned 0. The planned p-value needs all eight.
4. **The 1,000-draw null will take hours while the GPU sits idle (new).** Every call converts all 32 layers' weights to float64. Measured at 0.68 s for 4 layers on 4 CPU cores, or about 3 hours for the 2,000 calls, before lens matrices. Convert once and select the needed columns.
5. **The lambda rule contradicts itself when `nz > 50` and recovery is below 0.75 (new; needs a decision).** SPEC 4.3 says both halve and double. The code halves, which tends to keep more neurons. Example: `nz=80, recovery=0.60` gives halve. SPEC also leaves recovery between 0.75 and 0.80 undefined; the code accepts it.
6. **A failed Hugging Face upload is not retried for data prep or dense training (new; code reading).** The unit is already complete, so the relaunch returns before the upload.

Repository rules not met: no Phase E step registers its outputs in `catalog/`, and MATH-500 evaluations write no `config.json`.

## Checked and sound

- 12 of 12 Phase E contract tests pass. Phase E, headroom-probe and Phase D contract tests together: 33 passed. The full suite was not run on this commit.
- The real sparse loop ran on a tiny BF16 model with gradient checkpointing, through freezing and polishing.
- Control runs on a shared model do not leak into each other: the same mask gave the same result before and after a different one.
- No GSM8K train/test question overlap, using OpenAI's GitHub copy (7,473 and 1,319 rows).
- The lens stage runs end to end on a tiny model.
- Validation switches the model back to training mode, so gradient checkpointing stays on.
- `max_lora_rank=1` is rejected by vLLM v0.11.0 and earlier and accepted from v0.11.1. Pin the version.
