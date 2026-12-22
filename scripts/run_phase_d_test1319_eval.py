#!/usr/bin/env python3
"""Zero-retraining full GSM8K test-1319 strict-FP32 greedy evaluation for Phase D Stage 3 checkpoints.

Lessons from experiment-lessons.md baked in:
  - Uses ``os.environ.get("HF_TOKEN") or None`` (never ``KeyError``).
  - Keeps HF cache on local NVMe (``--cache-dir /root/.hf_cache``), NEVER ``/workspace/.cache``.
  - Verifies ``AutoTokenizer`` / ``AutoConfig`` and exact 150/150 prompt parity against ``cohort150``
    before loading weights onto CUDA.
  - Strictly IEEE FP32 (``allow_tf32=False``), left-padded ``batch_size=64``, ``cap=1024``.
  - Per-model resumable archival (``responses.jsonl``, ``summary.json``, ``complete.json``).
  - Never stops the Pod automatically.

Default model set (12 evals, ~1.8–2.2 hrs on A100-80GB @ bs=64):
  - ``base`` (untuned)
  - ``dense_k2`` (checkpoint-64 LoRA)
  - ``k2_reset_l0_s42``, ``k2_reset_l0_s43``
  - ``k2_layer_norm_matched_m0`` .. ``m7``

Optional flags: ``--include-layer-matched`` (+5), ``--include-gold`` (+11 or +16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402

GSM8K_DATASET_REPO = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_TEST_PARQUET = "main/test-00000-of-00001.parquet"
PHASE_D_HF_REPO = "Prasadmahadik/spar-sparse-rewiring-artifacts"
DENSE_K2_DEFAULT = "/workspace/neuron-audit/restored-k2/dense_k2/checkpoint-64"
COHORT150_DEFAULT = "/workspace/neuron-audit/restored-gold/plans/pilot2-sft-fp32-l4-batch8-v1/evaluation.items.json"

PROMPT_TEMPLATE = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nSolve the following problem step by step. "
    "End your response with a final line in the form #### <number>.\n\n"
    "Problem: {question}<|im_end|>\n<|im_start|>assistant\n"
)


def build_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question)


def load_gsm8k_test1319(
    *,
    cache_dir: str,
    cohort150_path: str | None = None,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    """Download pinned GSM8K test parquet (1,319 rows) and verify 100% prompt parity with cohort150."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pq_path = hf_hub_download(
        repo_id=GSM8K_DATASET_REPO,
        repo_type="dataset",
        revision=GSM8K_REVISION,
        filename=GSM8K_TEST_PARQUET,
        cache_dir=cache_dir,
        token=hf_token,
    )
    table = pq.read_table(pq_path)
    questions = table["question"].to_pylist()
    answers = table["answer"].to_pylist()
    if len(questions) != 1319:
        raise ValueError(f"Expected 1319 GSM8K test rows, got {len(questions)}")

    items = [
        {
            "id": f"gsm8k:test:{idx}",
            "source_split": "test",
            "source_index": idx,
            "dataset_revision": GSM8K_REVISION,
            "question": q,
            "prompt": build_prompt(q),
            "gold": a,
        }
        for idx, (q, a) in enumerate(zip(questions, answers))
    ]

    if cohort150_path and Path(cohort150_path).is_file():
        c150 = pdc.load_items_or_sequences(cohort150_path)
        by_idx = {it["source_index"]: it for it in items}
        mismatches = 0
        for row in c150:
            idx = int(row["source_index"])
            if by_idx[idx]["prompt"] != row["prompt"] or by_idx[idx]["gold"] != row["gold"]:
                mismatches += 1
        if mismatches:
            raise ValueError(f"Prompt/gold parity FAILED vs cohort150: {mismatches}/{len(c150)} mismatches!")
        print(f"[preflight] GSM8K test-1319 exact prompt & gold parity vs cohort150: {len(c150)}/{len(c150)} OK")
    return items


def _ensure_stage3_ckpt(
    local_root: Path,
    rel_dir: str,
    *,
    cache_dir: str,
    hf_repo: str,
    hf_token: str | None,
) -> tuple[Path, Path]:
    """Return (safetensors_path, config_json_path), downloading from HF if absent locally."""
    d = local_root / rel_dir
    st = d / "final_rewire_state.safetensors"
    cfg = d / "config.json"
    if st.is_file() and cfg.is_file():
        return st, cfg

    from huggingface_hub import hf_hub_download

    for fname in ("final_rewire_state.safetensors", "config.json"):
        hf_path = f"phase-d/stage3_random_k/{rel_dir}/{fname}"
        dl = hf_hub_download(
            repo_id=hf_repo,
            repo_type="dataset",
            filename=hf_path,
            cache_dir=cache_dir,
            token=hf_token,
        )
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_bytes(Path(dl).read_bytes())
    return st, cfg


def _restore_exact_rewire(model: Any, st_path: Path, cfg_path: Path, device: Any) -> int:
    import torch
    from safetensors.torch import load_file

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    active_raw = cfg.get("active_by_layer") or cfg.get("mask", {}).get("active_by_layer")
    if not active_raw:
        raise ValueError(f"{cfg_path}: missing active_by_layer")
    active_by_layer = {int(k): [int(j) for j in v] for k, v in active_raw.items()}

    # First set deterministic binary mask, then copy exact trained read tensors
    pdc.set_frozen_binary_mask(model, active_by_layer)
    sd = load_file(str(st_path))
    params = {k: v for k, v in model.named_parameters() if "rewire_" in k}
    copied = 0
    with torch.no_grad():
        for k, t in sd.items():
            if k in params and not k.endswith("rewire_log_alpha"):
                params[k].copy_(t.to(device=device, dtype=params[k].dtype))
                copied += 1
    if copied == 0:
        raise RuntimeError(f"Copied 0 rewire read parameters from {st_path}!")
    return copied


def _exact_perm_p_greater(a: Sequence[float], b: Sequence[float]) -> float:
    vals = list(a) + list(b)
    n1, n = len(a), len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    obs = sum(ranks[:n1])
    total = math.comb(n, n1)
    ge = sum(1 for idxs in combinations(range(n), n1) if sum(ranks[idx] for idx in idxs) >= obs - 1e-12)
    return ge / total


def _build_manifest(args: argparse.Namespace) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = [
        {"name": "base", "kind": "base", "group": "ref"},
    ]
    if args.dense_k2 and Path(args.dense_k2).is_dir():
        models.append({"name": "dense_k2", "kind": "lora", "group": "ref", "path": args.dense_k2})
    for sd in ("s42", "s43"):
        models.append({
            "name": f"k2_reset_l0_{sd}", "kind": "rewire", "group": "k2_reset_l0",
            "rel_dir": f"reset_l0/k2_{sd}",
        })
    for m in range(8):
        models.append({
            "name": f"k2_layer_norm_matched_m{m}", "kind": "rewire", "group": "k2_lnm",
            "rel_dir": f"draws/k2_layer_norm_matched_m{m}",
        })
    if args.include_layer_matched:
        for m in range(5):
            models.append({
                "name": f"k2_layer_matched_m{m}", "kind": "rewire", "group": "k2_lm",
                "rel_dir": f"draws/k2_layer_matched_m{m}",
            })
    if args.include_gold:
        for sd in ("s42", "s43"):
            models.append({
                "name": f"gold_reset_l0_{sd}", "kind": "rewire", "group": "gold_reset_l0",
                "rel_dir": f"reset_l0/gold_{sd}",
            })
        for m in range(8):
            models.append({
                "name": f"gold_layer_norm_matched_m{m}", "kind": "rewire", "group": "gold_lnm",
                "rel_dir": f"draws/gold_layer_norm_matched_m{m}",
            })
    return models


def _summarize_group_stats(out_dir: Path, models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per_model: dict[str, dict[str, Any]] = {}
    vec_tm: dict[str, np.ndarray] = {}
    for m in models:
        s_p = out_dir / m["name"] / "summary.json"
        if not s_p.is_file():
            continue
        s = json.loads(s_p.read_text(encoding="utf-8"))
        per_model[m["name"]] = {
            "group": m["group"],
            "true_math_acc": s["true_math_acc"],
            "true_math_correct": s["true_math_correct"],
            "v3_acc": s["v3_acc"],
            "v3_ok_tm_miss": s["v3_ok_tm_miss"],
            "tokens_mean": s["tokens_mean"],
            "capped": s["capped"],
            "eval_wall_sec": s.get("eval_wall_sec"),
        }
        vec_tm[m["name"]] = np.array([int(r["true_math_correct"]) for r in s["per_item"]], dtype=np.float64)

    comparisons: dict[str, Any] = {}
    for prefix, ref_g, cmp_groups in (
        ("k2", "k2_reset_l0", ("k2_lnm", "k2_lm")),
        ("gold", "gold_reset_l0", ("gold_lnm",)),
    ):
        ref_names = [m["name"] for m in models if m["group"] == ref_g and m["name"] in vec_tm]
        if not ref_names:
            continue
        ref_accs = [per_model[n]["true_math_acc"] for n in ref_names]
        ref_mat = np.stack([vec_tm[n] for n in ref_names], axis=0).mean(axis=0)
        for cg in cmp_groups:
            c_names = [m["name"] for m in models if m["group"] == cg and m["name"] in vec_tm]
            if not c_names:
                continue
            c_accs = [per_model[n]["true_math_acc"] for n in c_names]
            c_mat = np.stack([vec_tm[n] for n in c_names], axis=0).mean(axis=0)
            diff_q = ref_mat - c_mat
            se_q = float(diff_q.std(ddof=1) / math.sqrt(len(diff_q)))
            comparisons[f"{ref_g}_vs_{cg}"] = {
                "ref_mean_acc": round(float(np.mean(ref_accs)), 6),
                "cmp_mean_acc": round(float(np.mean(c_accs)), 6),
                "cmp_std_acc": round(float(np.std(c_accs, ddof=1)), 6) if len(c_accs) > 1 else 0.0,
                "gap_pp": round(100.0 * float(np.mean(ref_accs) - np.mean(c_accs)), 3),
                "paired_se_pp": round(100.0 * se_q, 3),
                "paired_t": round(float(diff_q.mean() / max(se_q, 1e-12)), 3),
                "q_reset_better": int((diff_q > 0).sum()),
                "q_rand_better": int((diff_q < 0).sum()),
                "q_ties": int((diff_q == 0).sum()),
                "exact_perm_p_one_sided_greater": round(_exact_perm_p_greater(ref_accs, c_accs), 6),
            }
    return {"per_model": per_model, "comparisons": comparisons}


def main() -> int:
    ap = argparse.ArgumentParser(description="Full GSM8K test-1319 strict-FP32 eval for Phase D Stage 3 checkpoints")
    ap.add_argument("--model-dir", required=True, help="Local NVMe path to pinned Qwen2.5-1.5B-Instruct snapshot")
    ap.add_argument("--stage3-root", default="/workspace/neuron-audit/c-attribution/phase-d/stage3_random_k")
    ap.add_argument("--dense-k2", default=DENSE_K2_DEFAULT)
    ap.add_argument("--cohort150-items", default=COHORT150_DEFAULT)
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-d/test1319")
    ap.add_argument("--cache-dir", default="/root/.hf_cache")
    ap.add_argument("--hf-repo", default=PHASE_D_HF_REPO)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit (0 = full 1319)")
    ap.add_argument("--include-layer-matched", action="store_true")
    ap.add_argument("--include-gold", action="store_true")
    ap.add_argument("--skip-hf-upload", action="store_true")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    # 1. Fast preflight: packages + tokenizer/config smoke test + exact cohort150 prompt parity
    pdc.preflight_check(
        {"model_dir": args.model_dir},
        require_peft=True,
        allow_transformers_v5=args.allow_transformers_v5,
    )
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    import torch
    from pilot_eval import rewire_module as rm
    from scripts import run_phase_b_causal_suite as pb

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    _ = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    print(f"[preflight] Model & tokenizer verified OK (vocab={len(tok)})")

    test_items = load_gsm8k_test1319(
        cache_dir=args.cache_dir,
        cohort150_path=args.cohort150_items,
        hf_token=hf_token,
    )
    if args.limit > 0:
        test_items = test_items[: args.limit]
        print(f"[smoke] Limiting evaluation to first {len(test_items)} questions")

    models = _build_manifest(args)
    stage3_root = Path(args.stage3_root)
    # Pre-resolve / download ALL checkpoints before touching CUDA (fail fast!)
    for m in models:
        if m["kind"] == "rewire":
            st, cfg = _ensure_stage3_ckpt(
                stage3_root, m["rel_dir"],
                cache_dir=args.cache_dir, hf_repo=args.hf_repo, hf_token=hf_token,
            )
            m["st_path"] = str(st)
            m["cfg_path"] = str(cfg)
    print(f"[preflight] All {len(models)} models verified on disk / downloaded from HF!")

    # 2. Load base model ONCE in strict IEEE FP32
    pdc.set_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Qwen2.5-1.5B-Instruct in strict FP32 on {device} (bs={args.batch_size}, n={len(test_items)}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, local_files_only=True
    ).to(device)
    model.eval()
    rm.install(model, rank=1)

    any_scorer_fail = False
    for idx, m in enumerate(models, start=1):
        m_dir = out_dir / m["name"]
        done_p = m_dir / "complete.json"
        sum_p = m_dir / "summary.json"
        if done_p.is_file() and sum_p.is_file():
            s = json.loads(sum_p.read_text(encoding="utf-8"))
            print(f"[{idx}/{len(models)}] SKIP (done): {m['name']} | TM={100*s['true_math_acc']:.2f}% | len={s['tokens_mean']:.1f}")
            continue

        m_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if m["kind"] == "base":
            with rm.off(model):
                res = pdc.eval_greedy_dual_fp32(
                    model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                    strict_invariants=False, responses_jsonl_path=m_dir / "responses.jsonl",
                )
        elif m["kind"] == "lora":
            with rm.off(model):
                with pb.dense_lora_overlay(model, m["path"]):
                    res = pdc.eval_greedy_dual_fp32(
                        model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                        strict_invariants=False, responses_jsonl_path=m_dir / "responses.jsonl",
                    )
        else:
            copied = _restore_exact_rewire(model, Path(m["st_path"]), Path(m["cfg_path"]), device)
            res = pdc.eval_greedy_dual_fp32(
                model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                strict_invariants=False, responses_jsonl_path=m_dir / "responses.jsonl",
            )
            res["rewire_param_tensors_copied"] = copied

        wall = round(time.perf_counter() - t0, 1)
        res["model_name"] = m["name"]
        res["group"] = m["group"]
        res["eval_wall_sec"] = wall
        res["batch_size"] = args.batch_size
        res["precision_mode"] = "strict_fp32"
        if res.get("v3_ok_tm_miss", 0) > 0:
            any_scorer_fail = True

        pdc.write_json_atomic(sum_p, res)
        pdc.write_json_atomic(done_p, {"complete": True, "n": res["n"], "eval_wall_sec": wall})
        print(
            f"[{idx}/{len(models)}] {m['name']:28s} | TM={100*res['true_math_acc']:6.2f}% ({res['true_math_correct']}/{res['n']}) "
            f"| v3={100*res['v3_acc']:6.2f}% | len={res['tokens_mean']:5.1f} | cap={res['capped']} | {wall:.1f}s"
        )

        # Flush rolling summary after every model
        roll = _summarize_group_stats(out_dir, models)
        roll["env"] = pdc.runtime_env_info("strict_fp32")
        pdc.write_json_atomic(out_dir / "test1319_summary.json", roll)

    roll = _summarize_group_stats(out_dir, models)
    roll["env"] = pdc.runtime_env_info("strict_fp32")
    pdc.write_json_atomic(out_dir / "test1319_summary.json", roll)

    print("\n=== PAIRED TEST-1319 COMPARISONS ===")
    print(json.dumps(roll["comparisons"], indent=2))

    if not args.skip_hf_upload and hf_token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=hf_token).upload_folder(
                repo_id=args.hf_repo,
                repo_type="dataset",
                folder_path=str(out_dir),
                path_in_repo="phase-d/test1319",
                commit_message="Phase D full GSM8K test-1319 eval results",
            )
            print("[backup] Uploaded test1319/ to HF cleanly.")
        except Exception as e:
            print(f"[WARN] HF upload failed (local /workspace files intact): {e}")

    print("ALL DONE! (Pod left running — stop manually when ready.)")
    return 2 if any_scorer_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
