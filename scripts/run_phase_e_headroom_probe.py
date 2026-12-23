#!/usr/bin/env python3
"""Phase E Step 0 (~3-5 min on A100/H100, zero training): Fast vLLM BF16 Headroom,
Rollout-Yield (Sampling-SFT k=2 & GRPO Mixed-Reward), MATH-500, and Neuronpedia Lens Probe.

Default target: ``meta-llama/Llama-3.1-8B-Instruct`` (pinned rev ``0e9e39f2...``).
Runs entirely via vLLM in BF16 on local NVMe cache (never ``/workspace/.cache``).

What this settles before launching full Phase E training:
  1. GSM8K test-1319 zero-shot greedy baseline (True-Math + flexible-v3, length, cap, style flags)
     + full Exp B subgroup headroom (1-2 / 3-4 / 5+ steps, DAG depth, %, $, ÷, math tiers).
  2. GSM8K train rollout yield on N=512 seeded prompts (G=8, T=0.7):
     - Unbiased pass@1, pass@2 (Sampling-SFT k=2 coverage), pass@4, pass@8.
     - GRPO mixed-reward fraction (0 < c < 8) — the exact fraction of prompts with non-zero GRPO gradient!
  3. Optional MATH-500 zero-shot greedy baseline (overall + Level 1..5) as ceiling-free backup.
  4. Official Neuronpedia J-Lens & R-Lens download + shape/finite sanity check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import phase_e_common as pec  # noqa: E402
from scripts import analyze_test1319_behavior as ab  # noqa: E402

LLAMA31_8B_REPO = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA31_8B_REV = "0e9e39f249a16976918f6564b8830bc894c89659"

GSM8K_REPO = "openai/gsm8k"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_TEST_PARQUET = "main/test-00000-of-00001.parquet"
GSM8K_TRAIN_PARQUET = "main/train-00000-of-00001.parquet"

MATH500_REPO = "HuggingFaceH4/MATH-500"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH500_FILE = "test.jsonl"

NEURONPEDIA_LENS_REPO = "neuronpedia/jacobian-lens"
DEFAULT_LENS_FILES: dict[str, list[str]] = {
    "meta-llama/Llama-3.1-8B-Instruct": [
        "llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt",
        "llama3.1-8b-it/rlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_rlens.pt",
    ],
    "Qwen/Qwen3-4B": [
        "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt",
        "qwen3-4b/jpp/Salesforce-wikitext/Qwen3-4B_jpp_lens.pt",
    ],
}

# Explicit pinned system prompt so Llama-3.1's default chat template never injects a wall-clock date string
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
GSM8K_USER_TEMPLATE = "Solve this math problem step by step.\n\n{question}"
MATH500_USER_TEMPLATE = (
    "Solve this math problem step by step and put your final answer inside \\boxed{{}}.\n\n{problem}"
)


def _resolve_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok
    try:
        from huggingface_hub import get_token

        return get_token() or None
    except Exception:
        return None


def render_chat_prompt(
    tokenizer: Any,
    user_content: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    enable_thinking: bool = False,
) -> str:
    """Render a deterministic chat prompt using the model's tokenizer template with an explicit
    system message (preventing Llama-3.1 date-header drift across pods/dates).
    """
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    # Pass enable_thinking=False when supported (e.g., Qwen3)
    try:
        return str(tokenizer.apply_chat_template(msgs, enable_thinking=enable_thinking, **kwargs))
    except TypeError:
        return str(tokenizer.apply_chat_template(msgs, **kwargs))


def collect_stop_token_ids(tokenizer: Any) -> list[int]:
    """Collect EOS + turn-end special token IDs (critical for Llama-3.1 <|eot_id|> = 128009)."""
    ids: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif isinstance(eos, (list, tuple)):
        ids.update(int(x) for x in eos if x is not None)
    for tok_str in ("<|eot_id|>", "<|im_end|>", "<|end_of_text|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
                ids.add(tid)
        except Exception:
            pass
    return sorted(ids)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Chen et al. (2021) pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n:
        raise ValueError(f"Invalid pass@k args: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


# ==============================================================================
# Clean MATH-500 Answer Extraction & Normalization (zero external sympy required)
# ==============================================================================

def extract_last_boxed(text: str) -> str | None:
    """Extract the content inside the last balanced ``\\boxed{...}`` (or ``\\fbox{...}``)."""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def _normalize_latex_math(s: str) -> str:
    t = str(s).strip()
    t = t.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    t = t.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = t.replace("\\cdot", "*").replace("\\times", "*")
    t = re.sub(r"\\text\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", t)
    # Remove trailing punctuation & whitespace
    t = t.strip().rstrip(".")
    # Remove thousands commas between digits (e.g. 1,200 -> 1200) without touching coordinate tuples like (1, 2)
    t = re.sub(r"(?<=\d),(?=\d{3}(?:\b|\D))", "", t)
    t = re.sub(r"\s+", "", t)
    # Strip outer parens only if they wrap the entire expression cleanly (not tuples with commas)
    if t.startswith("(") and t.endswith(")") and "," not in t:
        inner = t[1:-1]
        if inner.count("(") == inner.count(")"):
            t = inner
    return t


def _try_parse_math_fraction(norm: str) -> Fraction | None:
    # Handle exact LaTeX \frac{a}{b} (with optional leading minus)
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", norm)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        num = pdc._to_frac(m.group(2))
        den = pdc._to_frac(m.group(3))
        if num is not None and den is not None and den != 0:
            return sign * (num / den)
    return pdc._to_frac(norm)


def math500_answers_match(pred_text: str, gold_answer: str, *, capped: bool = False) -> tuple[bool, str | None]:
    if capped:
        return False, None
    pred_raw = extract_last_boxed(pred_text)
    if pred_raw is None:
        # Fallback to last-number extraction when gold itself is purely numeric
        g_norm = _normalize_latex_math(gold_answer)
        g_frac = _try_parse_math_fraction(g_norm)
        if g_frac is not None:
            tm = pdc.extract_true_math_last_number(pred_text, capped=False)
            if tm["extracted"] is not None:
                return tm["extracted"] == g_frac, str(tm["extracted"])
        return False, None

    p_norm = _normalize_latex_math(pred_raw)
    g_norm = _normalize_latex_math(gold_answer)
    if p_norm == g_norm:
        return True, pred_raw
    pf = _try_parse_math_fraction(p_norm)
    gf = _try_parse_math_fraction(g_norm)
    if pf is not None and gf is not None and pf == gf:
        return True, pred_raw
    return False, pred_raw


# ==============================================================================
# Subgroup & Rollout Summaries
# ==============================================================================

def summarize_gsm8k_subgroups(
    records: Sequence[Mapping[str, Any]],
    features_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute exact baseline True-Math accuracy, headroom (1 - acc), and mean len per Exp B subgroup."""
    buckets: dict[str, list[Mapping[str, Any]]] = {
        "steps_0_no_tags": [],
        "steps_1_2": [],
        "steps_3_4": [],
        "steps_5_plus": [],
        "steps_le_4": [],
        "depth_1_2": [],
        "depth_3_4": [],
        "depth_5_plus": [],
        "tier_pure_additive": [],
        "tier_integer_multiplicative": [],
        "tier_proportional_rational": [],
        "pct_yes": [],
        "dollar_yes": [],
        "div_yes": [],
        "frac_yes": [],
        "multi_op_yes": [],
    }
    for r in records:
        f = features_by_id[str(r["id"])]
        tg = f["tag_group"]
        if tg == "no_tags":
            buckets["steps_0_no_tags"].append(r)
        elif tg == "tags_1_2":
            buckets["steps_1_2"].append(r)
        elif tg == "tags_3_4":
            buckets["steps_3_4"].append(r)
        else:
            buckets["steps_5_plus"].append(r)
        if not f["is_long_5plus"]:
            buckets["steps_le_4"].append(r)

        dg = f["depth_group"]
        if dg in ("depth_1_2", "depth_3_4", "depth_5_plus"):
            buckets[dg].append(r)

        mt = f["math_tier"]
        if mt in ("pure_additive", "integer_multiplicative", "proportional_rational"):
            buckets[f"tier_{mt}"].append(r)

        if f["question_percent_marker"]:
            buckets["pct_yes"].append(r)
        if f["question_dollar_sign"]:
            buckets["dollar_yes"].append(r)
        if f["has_div"]:
            buckets["div_yes"].append(r)
        if f["question_numeric_fraction"]:
            buckets["frac_yes"].append(r)
        if f["any_multi_op_tag"]:
            buckets["multi_op_yes"].append(r)

    out: dict[str, dict[str, Any]] = {}
    for k, rows in buckets.items():
        n = len(rows)
        if n == 0:
            out[k] = {"n": 0}
            continue
        acc = sum(int(bool(x["true_math_correct"])) for x in rows) / n
        out[k] = {
            "n": n,
            "true_math_acc": round(acc, 6),
            "headroom_pp": round(100.0 * (1.0 - acc), 2),
            "tokens_mean": round(float(np.mean([x["tokens"] for x in rows])), 1),
        }
    return out


def summarize_rollout_yield(
    per_prompt_correct_counts: Sequence[int],
    n_samples: int,
    correct_lens: Sequence[int],
    wrong_lens: Sequence[int],
) -> dict[str, Any]:
    """Summarize Sampling-SFT (pass@2) coverage & GRPO mixed-reward (0 < c < G) yield."""
    n_prompts = len(per_prompt_correct_counts)
    if n_prompts == 0:
        raise ValueError("Empty rollout counts")
    all_wrong = sum(1 for c in per_prompt_correct_counts if c == 0)
    all_right = sum(1 for c in per_prompt_correct_counts if c == n_samples)
    mixed = n_prompts - all_wrong - all_right
    hist = {str(k): sum(1 for c in per_prompt_correct_counts if c == k) for k in range(n_samples + 1)}

    pass_k = {}
    for k in (1, 2, 4, 8):
        if k <= n_samples:
            pass_k[f"pass_at_{k}"] = round(
                float(np.mean([unbiased_pass_at_k(n_samples, c, k) for c in per_prompt_correct_counts])), 6
            )

    return {
        "n_prompts": n_prompts,
        "G": n_samples,
        **pass_k,
        "all_wrong_0_of_G": all_wrong,
        "all_wrong_pct": round(100.0 * all_wrong / n_prompts, 2),
        "mixed_reward_1_to_Gm1": mixed,
        "mixed_reward_pct": round(100.0 * mixed / n_prompts, 2),
        "saturated_G_of_G": all_right,
        "saturated_pct": round(100.0 * all_right / n_prompts, 2),
        "correct_count_histogram": hist,
        "mean_len_correct": round(float(np.mean(correct_lens)), 1) if correct_lens else None,
        "mean_len_wrong": round(float(np.mean(wrong_lens)), 1) if wrong_lens else None,
    }


def verify_lens_pt_file(path: str | Path) -> dict[str, Any]:
    """Load a Neuronpedia J-Lens / R-Lens .pt checkpoint on CPU and verify finite tensors & shapes."""
    import torch

    p = Path(path)
    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    info: dict[str, Any] = {"file": str(p), "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
    tensors: dict[str, Any] = {}
    if isinstance(obj, torch.Tensor):
        tensors["tensor"] = obj
    elif isinstance(obj, dict):
        info["top_keys"] = sorted(str(k) for k in obj.keys())
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                tensors[str(k)] = v
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(sv, torch.Tensor):
                        tensors[f"{k}.{sk}"] = sv
    n_nonfinite = 0
    shapes: dict[str, list[int]] = {}
    dtypes: set[str] = set()
    for k, t in tensors.items():
        shapes[k] = list(t.shape)
        dtypes.add(str(t.dtype))
        if not torch.isfinite(t.float()).all():
            n_nonfinite += 1
    info["n_tensors"] = len(tensors)
    info["dtypes"] = sorted(dtypes)
    info["nonfinite_tensors"] = n_nonfinite
    info["sample_shapes"] = dict(list(shapes.items())[:6])
    if len(tensors) == 0 or n_nonfinite > 0:
        raise RuntimeError(f"Lens verification FAILED for {p}: n_tensors={len(tensors)}, nonfinite={n_nonfinite}")
    return info


# ==============================================================================
# Main GPU Runner (vLLM BF16)
# ==============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase E Step 0: vLLM BF16 Headroom, Rollout Yield, MATH-500, & Lens Probe")
    ap.add_argument("--model-id", default=LLAMA31_8B_REPO)
    ap.add_argument("--revision", default=None, help="HF model revision (defaults to pinned rev for Llama-3.1-8B)")
    ap.add_argument("--model-dir", default=None, help="Optional pre-downloaded local NVMe snapshot dir")
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-e/headroom_probe")
    ap.add_argument("--cache-dir", default="/root/.hf_cache")
    ap.add_argument("--lens-dir", default="/root/lenses")
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--math500-cap", type=int, default=1536)
    ap.add_argument("--rollout-prompts", type=int, default=512)
    ap.add_argument("--rollout-g", type=int, default=8)
    ap.add_argument("--rollout-temp", type=float, default=0.7)
    ap.add_argument("--rollout-top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--max-model-len", type=int, default=2560)
    ap.add_argument("--skip-math500", action="store_true")
    ap.add_argument("--skip-lenses", action="store_true")
    ap.add_argument("--hf-repo", default="Prasadmahadik/spar-sparse-rewiring-artifacts")
    ap.add_argument("--skip-hf-upload", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    hf_token = _resolve_hf_token()
    rev = args.revision or (LLAMA31_8B_REV if args.model_id == LLAMA31_8B_REPO else None)
    slug = args.model_id.replace("/", "--")
    out_dir = Path(args.out_dir) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    # 1. Resolve/download model to local NVMe (never /workspace/.cache!)
    if args.model_dir and Path(args.model_dir).is_dir():
        model_path = args.model_dir
    else:
        local_model_dir = Path("/root/models") / slug
        print(f"[1/5] Downloading {args.model_id} (rev={rev}) -> {local_model_dir} ...")
        model_path = snapshot_download(
            repo_id=args.model_id,
            revision=rev,
            local_dir=str(local_model_dir),
            cache_dir=args.cache_dir,
            token=hf_token,
            ignore_patterns=["original/*"],  # skip duplicate Meta .pth weights on Llama repos!
        )

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    stop_ids = collect_stop_token_ids(tok)
    sample_prompt = render_chat_prompt(tok, GSM8K_USER_TEMPLATE.format(question="What is 2 + 2?"))
    prompt_sha = hashlib.sha256(sample_prompt.encode("utf-8")).hexdigest()
    print(f"[preflight] Tokenizer OK | stop_token_ids={stop_ids} | prompt_sha={prompt_sha[:12]}")

    # 2. Download pinned GSM8K test & train parquets
    test_pq = hf_hub_download(
        repo_id=GSM8K_REPO, repo_type="dataset", revision=GSM8K_REV,
        filename=GSM8K_TEST_PARQUET, cache_dir=args.cache_dir, token=hf_token,
    )
    train_pq = hf_hub_download(
        repo_id=GSM8K_REPO, repo_type="dataset", revision=GSM8K_REV,
        filename=GSM8K_TRAIN_PARQUET, cache_dir=args.cache_dir, token=hf_token,
    )
    t_test = pq.read_table(test_pq)
    test_qs, test_as = t_test["question"].to_pylist(), t_test["answer"].to_pylist()
    assert len(test_qs) == 1319, len(test_qs)
    test_feats = {
        f"gsm8k:test:{i}": ab.extract_question_features(i, q, a)
        for i, (q, a) in enumerate(zip(test_qs, test_as))
    }

    t_train = pq.read_table(train_pq)
    train_qs, train_as = t_train["question"].to_pylist(), t_train["answer"].to_pylist()
    rng = np.random.default_rng(args.seed)
    tr_idxs = sorted(int(x) for x in rng.choice(len(train_qs), size=min(args.rollout_prompts, len(train_qs)), replace=False))

    # 3. Boot persistent vLLM engine in BF16
    print(f"[2/5] Booting vLLM BF16 engine from {model_path} ...")
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        seed=args.seed,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    # --- Probe 1: GSM8K test-1319 Zero-Shot Greedy ---
    print(f"[3/5] Running GSM8K test-1319 zero-shot greedy (cap={args.cap}) ...")
    t0 = time.perf_counter()
    test_prompt_strs = [render_chat_prompt(tok, GSM8K_USER_TEMPLATE.format(question=q)) for q in test_qs]
    test_prompt_inputs = [{"prompt_token_ids": [int(x) for x in tok.encode(p, add_special_tokens=False)]} for p in test_prompt_strs]
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=args.cap, stop_token_ids=stop_ids)
    outs_test = llm.generate(test_prompt_inputs, sp_greedy)
    if args.model_id == LLAMA31_8B_REPO:
        pec.assert_vllm_output_single_bos(outs_test)
    gsm_records: list[dict[str, Any]] = []
    for i, (out, gold) in enumerate(zip(outs_test, test_as)):
        cand = out.outputs[0]
        c_ids = [int(x) for x in cand.token_ids]
        capped = (cand.finish_reason == "length") or (len(c_ids) >= args.cap)
        gsm_records.append({
            "id": f"gsm8k:test:{i}",
            "gold": gold,
            "prompt_tokens": len(out.prompt_token_ids),
            "tokens": len(c_ids),
            "stop_reason": str(cand.finish_reason),
            "capped": capped,
            "text": cand.text,
        })
    pdc.write_jsonl_atomic(out_dir / "gsm8k_test1319_responses.jsonl", gsm_records)
    gsm_dual = pdc.score_dual(gsm_records, strict_invariants=False)
    gsm_subgroups = summarize_gsm8k_subgroups(gsm_dual["per_item"], test_feats)
    gsm_wall = round(time.perf_counter() - t0, 1)
    print(
        f"  [GSM8K test-1319] TM={100*gsm_dual['true_math_acc']:.2f}% ({gsm_dual['true_math_correct']}/1319) "
        f"| v3={100*gsm_dual['v3_acc']:.2f}% (fp={gsm_dual['v3_ok_tm_miss']}) "
        f"| len={gsm_dual['tokens_mean']:.1f} | cap={gsm_dual['capped']} | {gsm_wall}s"
    )
    print(
        f"  [Headroom] overall={100*(1-gsm_dual['true_math_acc']):.2f} pp "
        f"| 1-2 steps={100*gsm_subgroups['steps_1_2']['true_math_acc']:.1f}% "
        f"| 3-4 steps={100*gsm_subgroups['steps_3_4']['true_math_acc']:.1f}% "
        f"| 5+ steps={100*gsm_subgroups['steps_5_plus']['true_math_acc']:.1f}% "
        f"| depth 5+={100*gsm_subgroups['depth_5_plus']['true_math_acc']:.1f}%"
    )

    # --- Probe 2: GSM8K Train Rollout Yield (pass@k + GRPO mixed-reward fraction) ---
    print(f"[4/5] Running GSM8K train rollout probe (N={len(tr_idxs)}, G={args.rollout_g}, T={args.rollout_temp}) ...")
    t1 = time.perf_counter()
    tr_prompt_strs = [render_chat_prompt(tok, GSM8K_USER_TEMPLATE.format(question=train_qs[idx])) for idx in tr_idxs]
    tr_prompt_inputs = [{"prompt_token_ids": [int(x) for x in tok.encode(p, add_special_tokens=False)]} for p in tr_prompt_strs]
    sp_roll = SamplingParams(
        n=args.rollout_g,
        temperature=args.rollout_temp,
        top_p=args.rollout_top_p,
        max_tokens=args.cap,
        stop_token_ids=stop_ids,
        seed=args.seed,
    )
    outs_roll = llm.generate(tr_prompt_inputs, sp_roll)
    if args.model_id == LLAMA31_8B_REPO:
        pec.assert_vllm_output_single_bos(outs_roll)
    counts: list[int] = []
    c_lens: list[int] = []
    w_lens: list[int] = []
    for idx, out in zip(tr_idxs, outs_roll):
        gold_frac = pdc.parse_gold_fraction(train_as[idx])
        c = 0
        for cand in out.outputs:
            tlen = len(cand.token_ids)
            capped = (cand.finish_reason == "length") or (tlen >= args.cap)
            tm = pdc.extract_true_math_last_number(cand.text, capped=capped)
            ok = (tm["status"] == "valid") and (tm["extracted"] == gold_frac)
            if ok:
                c += 1
                c_lens.append(tlen)
            else:
                w_lens.append(tlen)
        counts.append(c)
    rollout_summary = summarize_rollout_yield(counts, args.rollout_g, c_lens, w_lens)
    rollout_summary["wall_sec"] = round(time.perf_counter() - t1, 1)
    print(
        f"  [Rollouts N={len(tr_idxs)}×G={args.rollout_g}] pass@1={100*rollout_summary['pass_at_1']:.2f}% "
        f"| pass@2={100*rollout_summary['pass_at_2']:.2f}% | pass@8={100*rollout_summary['pass_at_8']:.2f}% "
        f"| GRPO mixed(1..7)={rollout_summary['mixed_reward_pct']:.1f}% "
        f"| saturated(8/8)={rollout_summary['saturated_pct']:.1f}% | all_wrong(0/8)={rollout_summary['all_wrong_pct']:.1f}% "
        f"| {rollout_summary['wall_sec']}s"
    )

    # --- Probe 3: Optional MATH-500 Zero-Shot Greedy ---
    math500_summary: dict[str, Any] | None = None
    if not args.skip_math500:
        print(f"[5/5] Running MATH-500 zero-shot greedy (N=500, cap={args.math500_cap}) ...")
        t2 = time.perf_counter()
        m500_p = hf_hub_download(
            repo_id=MATH500_REPO, repo_type="dataset", revision=MATH500_REV,
            filename=MATH500_FILE, cache_dir=args.cache_dir, token=hf_token,
        )
        m500_rows = [json.loads(line) for line in Path(m500_p).read_text(encoding="utf-8").splitlines() if line.strip()]
        m500_prompt_strs = [render_chat_prompt(tok, MATH500_USER_TEMPLATE.format(problem=r["problem"])) for r in m500_rows]
        m500_prompt_inputs = [{"prompt_token_ids": [int(x) for x in tok.encode(p, add_special_tokens=False)]} for p in m500_prompt_strs]
        sp_m500 = SamplingParams(temperature=0.0, max_tokens=args.math500_cap, stop_token_ids=stop_ids)
        outs_m500 = llm.generate(m500_prompt_inputs, sp_m500)
        if args.model_id == LLAMA31_8B_REPO:
            pec.assert_vllm_output_single_bos(outs_m500)
        by_lvl: dict[int, list[int]] = {}
        ok_tot = 0
        cap_tot = 0
        lens_m500: list[int] = []
        m500_out_rows: list[dict[str, Any]] = []
        for idx, (row, out) in enumerate(zip(m500_rows, outs_m500)):
            cand = out.outputs[0]
            tlen = len(cand.token_ids)
            capped = (cand.finish_reason == "length") or (tlen >= args.math500_cap)
            ok, pred = math500_answers_match(cand.text, str(row["answer"]), capped=capped)
            ok_tot += int(ok)
            cap_tot += int(capped)
            lens_m500.append(tlen)
            lvl = int(row.get("level", 0))
            by_lvl.setdefault(lvl, []).append(int(ok))
            m500_out_rows.append({
                "id": row.get("unique_id", f"math500:{idx}"),
                "level": lvl,
                "subject": row.get("subject"),
                "gold": row["answer"],
                "pred": pred,
                "correct": ok,
                "tokens": tlen,
                "capped": capped,
                "text": cand.text,
            })
        pdc.write_jsonl_atomic(out_dir / "math500_responses.jsonl", m500_out_rows)
        n_m = len(m500_rows)
        math500_summary = {
            "n": n_m,
            "correct": ok_tot,
            "acc": round(ok_tot / max(n_m, 1), 6),
            "headroom_pp": round(100.0 * (1.0 - ok_tot / max(n_m, 1)), 2),
            "tokens_mean": round(float(np.mean(lens_m500)), 1),
            "capped": cap_tot,
            "by_level": {
                f"L{lvl}": {"n": len(vs), "acc": round(float(np.mean(vs)), 4)}
                for lvl, vs in sorted(by_lvl.items())
            },
            "wall_sec": round(time.perf_counter() - t2, 1),
        }
        print(
            f"  [MATH-500] acc={100*math500_summary['acc']:.2f}% ({ok_tot}/{n_m}) "
            f"| headroom={math500_summary['headroom_pp']:.1f} pp | len={math500_summary['tokens_mean']:.1f} "
            f"| cap={cap_tot} | {math500_summary['wall_sec']}s"
        )
        print("  [MATH-500 by level]", math500_summary["by_level"])

    # Free vLLM GPU memory cleanly before CPU lens checks
    del llm

    # --- Probe 4: Official Neuronpedia Lens Verification ---
    lens_checks: list[dict[str, Any]] = []
    if not args.skip_lenses and args.model_id in DEFAULT_LENS_FILES:
        Path(args.lens_dir).mkdir(parents=True, exist_ok=True)
        for rel in DEFAULT_LENS_FILES[args.model_id]:
            print(f"[lens] Verifying {NEURONPEDIA_LENS_REPO}/{rel} ...")
            lp = hf_hub_download(
                repo_id=NEURONPEDIA_LENS_REPO,
                repo_type="model",
                filename=rel,
                cache_dir=args.cache_dir,
                local_dir=args.lens_dir,
                token=hf_token,
            )
            linfo = verify_lens_pt_file(lp)
            lens_checks.append(linfo)
            print(f"  [lens OK] {Path(lp).name}: {linfo['size_mb']} MB | {linfo['n_tensors']} tensors | dtypes={linfo['dtypes']} | shapes={linfo['sample_shapes']}")

    # Assemble & save full summary
    gsm_compact = {k: v for k, v in gsm_dual.items() if k != "per_item"}
    gsm_compact["wall_sec"] = gsm_wall
    gsm_compact["headroom_pp"] = round(100.0 * (1.0 - float(gsm_dual["true_math_acc"])), 2)
    summary = {
        "model_id": args.model_id,
        "revision": rev,
        "dtype": "bfloat16",
        "backend": "vllm",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "sample_rendered_prompt": sample_prompt,
        "prompt_template_sha256": prompt_sha,
        "stop_token_ids": stop_ids,
        "gsm8k_test1319": gsm_compact,
        "gsm8k_test1319_subgroups": gsm_subgroups,
        "gsm8k_train_rollouts": rollout_summary,
        "math500": math500_summary,
        "neuronpedia_lenses": lens_checks,
        "total_wall_sec": round(time.perf_counter() - t_start, 1),
    }
    sum_path = out_dir / "headroom_probe_summary.json"
    pdc.write_json_atomic(sum_path, summary)
    pdc.write_json_atomic(out_dir / "gsm8k_test1319_summary.json", gsm_dual)
    print(f"\n[DONE] Wrote {sum_path} (total wall={summary['total_wall_sec']}s)")

    if not args.skip_hf_upload:
        try:
            HfApi(token=hf_token).upload_folder(
                folder_path=str(out_dir),
                path_in_repo=f"phase-e/headroom_probe/{slug}",
                repo_id=args.hf_repo,
                repo_type="dataset",
                commit_message=f"Upload Phase E Step 0 headroom probe for {args.model_id}",
            )
            print(f"[HF] Uploaded {out_dir} -> hf://{args.hf_repo}/phase-e/headroom_probe/{slug}/")
        except Exception as exc:
            print(f"[HF WARN] Upload skipped/failed: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
