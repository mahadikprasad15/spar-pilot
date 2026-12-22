#!/usr/bin/env python3
"""Zero-retraining full GSM8K test-1319 strict-FP32 greedy evaluation for Phase D Stage 3 checkpoints.

Lessons from experiment-lessons.md baked in:
  - Disables ``HF_HUB_ENABLE_HF_TRANSFER=0`` before importing ``huggingface_hub``.
  - Uses ``os.environ.get("HF_TOKEN") or get_token()`` (works with either env var or ``hf auth login``).
  - Keeps HF cache on local NVMe (``--cache-dir /root/.hf_cache``), NEVER ``/workspace/.cache``.
  - Verifies required packages (``pyarrow``, ``huggingface_hub``, ``torch``, ``transformers``,
    ``safetensors``), ``AutoTokenizer`` / ``AutoConfig``, ``dense_k2`` adapter files, and exact
    150/150 prompt+gold parity against ``cohort150`` BEFORE loading weights onto CUDA.
  - Matches sealed Phase A–D numerics: strict IEEE FP32 (``allow_tf32=False``),
    ``attn_implementation="eager"``, left-padded greedy decoding, ``cap=1024``.
  - Strict checkpoint restore verification: exact ``4 * n_layers`` read tensors copied, bit-for-bit
    mask parity between ``final_rewire_state.safetensors`` and ``config.json``, and automatic
    ``cohort150`` 150-question subset parity cross-check against Stage 3's saved results.
  - Per-model resumable archival (``responses.jsonl``, ``summary.json``, ``complete.json``) with
    length-verified resume (never silently reuses a ``--limit`` smoke test as a full 1,319 run).
  - Never stops the Pod automatically.

Default model set (12 evals, ~2.5–3.5 hrs on A100-80GB @ bs=32 in strict FP32):
  - ``base`` (untuned)
  - ``dense_k2`` (checkpoint-64 LoRA)
  - ``k2_reset_l0_s42``, ``k2_reset_l0_s43``
  - ``k2_layer_norm_matched_m0`` .. ``m7``

Optional flags: ``--include-layer-matched`` (+5), ``--include-gold`` (+10).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

# Guard against RunPod images with HF_HUB_ENABLE_HF_TRANSFER=1 without hf_transfer installed
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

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


def _resolve_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok
    try:
        from huggingface_hub import get_token

        tok = get_token()
        return tok or None
    except Exception:
        return None


def _check_extra_packages(pkgs: Sequence[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for pkg in pkgs:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:
            missing.append(f"{pkg} ({exc})")
    if missing:
        raise RuntimeError(f"Phase D test-1319 preflight missing required packages: {', '.join(missing)}")
    return versions


def load_gsm8k_test1319(
    *,
    cache_dir: str,
    cohort150_path: str | None = None,
    require_cohort150: bool = True,
    hf_token: str | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Download pinned GSM8K test parquet (1,319 rows) and verify 100% prompt parity with cohort150.

    Returns ``(items, cohort150_id_set)``.
    """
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

    cohort150_ids: set[str] = set()
    if cohort150_path and Path(cohort150_path).is_file():
        c150 = pdc.load_items_or_sequences(cohort150_path)
        by_idx = {it["source_index"]: it for it in items}
        mismatches = 0
        for row in c150:
            idx = int(row["source_index"])
            cohort150_ids.add(f"gsm8k:test:{idx}")
            if by_idx[idx]["prompt"] != row["prompt"] or by_idx[idx]["gold"] != row["gold"]:
                mismatches += 1
        if mismatches:
            raise ValueError(f"Prompt/gold parity FAILED vs cohort150: {mismatches}/{len(c150)} mismatches!")
        print(f"[preflight] GSM8K test-1319 exact prompt & gold parity vs cohort150: {len(c150)}/{len(c150)} OK")
    elif require_cohort150:
        raise FileNotFoundError(
            f"cohort150 reference file not found at {cohort150_path!r}; "
            "pass --cohort150-items <path> or --allow-missing-cohort150 to skip parity check."
        )
    else:
        print(f"[WARN] Skipping cohort150 prompt parity check (--allow-missing-cohort150; missing {cohort150_path})")
    return items, cohort150_ids


def _ensure_stage3_ckpt(
    local_root: Path,
    rel_dir: str,
    *,
    cache_dir: str,
    hf_repo: str,
    hf_token: str | None,
) -> tuple[Path, Path]:
    """Return (safetensors_path, config_json_path), downloading from HF if absent or empty locally."""
    d = local_root / rel_dir
    st = d / "final_rewire_state.safetensors"
    cfg = d / "config.json"
    if st.is_file() and st.stat().st_size > 0 and cfg.is_file() and cfg.stat().st_size > 0:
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
        target = d / fname
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(Path(dl).read_bytes())
        tmp.replace(target)
    if st.stat().st_size == 0 or cfg.stat().st_size == 0:
        raise RuntimeError(f"Downloaded empty checkpoint file under {d}")
    return st, cfg


def _active_by_layer_from_state_dict(sd: Mapping[str, Any]) -> dict[int, list[int]]:
    """Extract exact active neuron indices per layer from saved ``rewire_log_alpha`` tensors."""
    import torch
    from pilot_eval import rewire_module as rm

    active: dict[int, list[int]] = {}
    for k, v in sd.items():
        if not k.endswith("rewire_log_alpha"):
            continue
        parts = k.split(".")
        L = int(next(parts[i + 1] for i, tok in enumerate(parts) if tok == "layers"))
        z_det = rm.deterministic_gate(v.float().cpu())
        idxs = sorted(int(j) for j in torch.nonzero(z_det > 0.0, as_tuple=False).flatten().tolist())
        if idxs:
            active[L] = idxs
    return active


def _restore_exact_rewire(model: Any, st_path: Path, cfg_path: Path, device: Any) -> int:
    """Restore exact Stage 3 rewire weights with strict tensor-count & mask-parity checks."""
    import torch
    from safetensors.torch import load_file
    from pilot_eval import rewire_module as rm

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    active_raw = cfg.get("active_by_layer") or cfg.get("mask", {}).get("active_by_layer")
    if not active_raw:
        raise ValueError(f"{cfg_path}: missing active_by_layer")
    active_by_layer = {int(k): sorted({int(j) for j in v}) for k, v in active_raw.items() if v}

    sd = load_file(str(st_path))
    sd_active = _active_by_layer_from_state_dict(sd)
    if sd_active and sd_active != active_by_layer:
        raise ValueError(
            f"{st_path}: saved rewire_log_alpha mask differs from {cfg_path} active_by_layer! "
            f"sd_layers={sorted(sd_active.keys())} cfg_layers={sorted(active_by_layer.keys())}"
        )

    # First set deterministic binary mask, then copy exact trained read tensors
    pdc.set_frozen_binary_mask(model, active_by_layer)
    mods = rm.modules(model)
    for mod in mods:
        mod.enabled = True
    read_params = {
        k: v for k, v in model.named_parameters()
        if "rewire_" in k and not k.endswith("rewire_log_alpha")
    }
    expected = 4 * len(mods)
    if len(read_params) != expected:
        raise RuntimeError(f"Expected {expected} rewire read parameters on model, found {len(read_params)}")

    copied = 0
    missing_keys: list[str] = []
    with torch.no_grad():
        for k, param in read_params.items():
            if k not in sd:
                missing_keys.append(k)
                continue
            t = sd[k]
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f"{st_path}: shape mismatch for {k}: {tuple(t.shape)} vs {tuple(param.shape)}")
            param.copy_(t.to(device=device, dtype=param.dtype))
            copied += 1

    if missing_keys or copied != expected:
        raise RuntimeError(
            f"{st_path}: copied {copied}/{expected} rewire read tensors (missing={missing_keys[:5]})"
        )
    if not all(mod.enabled for mod in mods):
        raise RuntimeError("One or more RewireMLP modules remained disabled after restore!")
    return copied


def _load_stage3_c150_ref(stage3_root: Path, rel_dir: str) -> dict[str, Any] | None:
    p = stage3_root / rel_dir / "cohort150_greedy.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _compute_subset_metrics(
    per_item: Sequence[Mapping[str, Any]],
    subset_ids: set[str],
    *,
    include: bool = True,
) -> dict[str, Any] | None:
    rows = [r for r in per_item if (str(r.get("id")) in subset_ids) == include]
    if not rows:
        return None
    n = len(rows)
    tm_ok = sum(int(bool(r["true_math_correct"])) for r in rows)
    v3_ok = sum(int(bool(r["v3_correct"])) for r in rows)
    toks = [float(r["tokens"]) for r in rows]
    return {
        "n": n,
        "true_math_correct": tm_ok,
        "true_math_acc": round(tm_ok / n, 6),
        "v3_correct": v3_ok,
        "v3_acc": round(v3_ok / n, 6),
        "tokens_mean": round(float(np.mean(toks)), 4),
    }


def _build_manifest(args: argparse.Namespace) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = [
        {"name": "base", "kind": "base", "group": "ref"},
    ]
    if not args.skip_dense_k2:
        dense_dir = Path(args.dense_k2)
        cfg_p = dense_dir / "adapter_config.json"
        st_p = dense_dir / "adapter_model.safetensors"
        if not (cfg_p.is_file() and st_p.is_file()):
            raise FileNotFoundError(
                f"dense_k2 adapter incomplete or missing at {args.dense_k2!r} "
                "(expected adapter_config.json + adapter_model.safetensors; pass --skip-dense-k2 to omit)"
            )
        models.append({"name": "dense_k2", "kind": "lora", "group": "ref", "path": str(dense_dir)})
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


def _mcnemar_exact(gains: int, losses: int) -> float:
    """Two-sided exact McNemar p from discordant counts (exact binomial, p = 0.5)."""
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _paired_comparison(
    ref_accs: Sequence[float],
    ref_mat: np.ndarray,
    cmp_accs: Sequence[float],
    cmp_mat: np.ndarray,
    *,
    is_single_pair: bool = False,
) -> dict[str, Any]:
    diff_q = ref_mat - cmp_mat
    se_q = float(diff_q.std(ddof=1) / math.sqrt(len(diff_q))) if len(diff_q) > 1 else 0.0
    t_stat = float(diff_q.mean() / se_q) if se_q > 1e-12 else 0.0
    q_better = int((diff_q > 0).sum())
    q_worse = int((diff_q < 0).sum())
    q_ties = int((diff_q == 0).sum())
    out: dict[str, Any] = {
        "n_questions": int(len(diff_q)),
        "ref_n_models": len(ref_accs),
        "cmp_n_models": len(cmp_accs),
        "ref_mean_acc": round(float(np.mean(ref_accs)), 6),
        "cmp_mean_acc": round(float(np.mean(cmp_accs)), 6),
        "cmp_std_acc": round(float(np.std(cmp_accs, ddof=1)), 6) if len(cmp_accs) > 1 else 0.0,
        "gap_pp": round(100.0 * float(np.mean(ref_accs) - np.mean(cmp_accs)), 3),
        "paired_se_pp": round(100.0 * se_q, 3),
        "paired_t": round(t_stat, 3),
        "q_ref_better": q_better,
        "q_cmp_better": q_worse,
        "q_ties": q_ties,
    }
    if is_single_pair:
        out["mcnemar_exact_p_two_sided"] = round(float(_mcnemar_exact(q_better, q_worse)), 6)
    elif len(ref_accs) >= 1 and len(cmp_accs) >= 2:
        mw_gt = pdc.exact_mann_whitney_u_pvalue(ref_accs, cmp_accs, alternative="greater")
        mw_2s = pdc.exact_mann_whitney_u_pvalue(ref_accs, cmp_accs, alternative="two-sided")
        out["exact_perm_p_one_sided_greater"] = mw_gt["p_value"]
        out["exact_perm_p_two_sided"] = mw_2s["p_value"]
    return out


def _summarize_group_stats(
    out_dir: Path,
    models: Sequence[Mapping[str, Any]],
    *,
    cohort150_ids: set[str] | None = None,
) -> dict[str, Any]:
    per_model: dict[str, dict[str, Any]] = {}
    vec_tm: dict[str, np.ndarray] = {}
    vec_tm_fresh: dict[str, np.ndarray] = {}
    c150_set = cohort150_ids or set()

    for m in models:
        s_p = out_dir / m["name"] / "summary.json"
        if not s_p.is_file():
            continue
        s = json.loads(s_p.read_text(encoding="utf-8"))
        per_item = s.get("per_item", [])
        entry: dict[str, Any] = {
            "group": m["group"],
            "n": s["n"],
            "true_math_acc": s["true_math_acc"],
            "true_math_correct": s["true_math_correct"],
            "v3_acc": s["v3_acc"],
            "v3_ok_tm_miss": s["v3_ok_tm_miss"],
            "tokens_mean": s["tokens_mean"],
            "capped": s["capped"],
            "eval_wall_sec": s.get("eval_wall_sec"),
        }
        if c150_set and per_item:
            sub_ov = _compute_subset_metrics(per_item, c150_set, include=True)
            sub_fr = _compute_subset_metrics(per_item, c150_set, include=False)
            if sub_ov is not None:
                entry["cohort150_overlap"] = sub_ov
            if sub_fr is not None:
                entry["fresh_unseen"] = sub_fr
                vec_tm_fresh[m["name"]] = np.array(
                    [int(r["true_math_correct"]) for r in per_item if str(r.get("id")) not in c150_set],
                    dtype=np.float64,
                )
        if "stage3_c150_parity" in s:
            entry["stage3_c150_parity"] = s["stage3_c150_parity"]
        per_model[m["name"]] = entry
        vec_tm[m["name"]] = np.array([int(r["true_math_correct"]) for r in per_item], dtype=np.float64)

    def _build_comparisons(v_map: Mapping[str, np.ndarray], acc_getter) -> dict[str, Any]:
        comps: dict[str, Any] = {}
        # Group-vs-group comparisons (Reset-L0 vs Random-K tiers)
        for ref_g, cmp_groups in (
            ("k2_reset_l0", ("k2_lnm", "k2_lm")),
            ("gold_reset_l0", ("gold_lnm",)),
        ):
            ref_names = [m["name"] for m in models if m["group"] == ref_g and m["name"] in v_map]
            if not ref_names:
                continue
            ref_accs = [acc_getter(n) for n in ref_names]
            ref_mat = np.stack([v_map[n] for n in ref_names], axis=0).mean(axis=0)
            for cg_name in cmp_groups:
                c_names = [m["name"] for m in models if m["group"] == cg_name and m["name"] in v_map]
                if not c_names:
                    continue
                c_accs = [acc_getter(n) for n in c_names]
                c_mat = np.stack([v_map[n] for n in c_names], axis=0).mean(axis=0)
                comps[f"{ref_g}_vs_{cg_name}"] = _paired_comparison(ref_accs, ref_mat, c_accs, c_mat)

            # Also compare Reset-L0 and Random-K against base and dense_k2 references
            for baseline in ("base", "dense_k2"):
                if baseline in v_map:
                    comps[f"{ref_g}_vs_{baseline}"] = _paired_comparison(
                        ref_accs, ref_mat, [acc_getter(baseline)], v_map[baseline]
                    )
            for cg_name in cmp_groups:
                c_names = [m["name"] for m in models if m["group"] == cg_name and m["name"] in v_map]
                if not c_names:
                    continue
                c_accs = [acc_getter(n) for n in c_names]
                c_mat = np.stack([v_map[n] for n in c_names], axis=0).mean(axis=0)
                for baseline in ("base", "dense_k2"):
                    if baseline in v_map:
                        comps[f"{cg_name}_vs_{baseline}"] = _paired_comparison(
                            c_accs, c_mat, [acc_getter(baseline)], v_map[baseline]
                        )

        # Single-model ref vs ref (dense_k2 vs base)
        if "dense_k2" in v_map and "base" in v_map:
            comps["dense_k2_vs_base"] = _paired_comparison(
                [acc_getter("dense_k2")], v_map["dense_k2"],
                [acc_getter("base")], v_map["base"],
                is_single_pair=True,
            )
        return comps

    comparisons = _build_comparisons(vec_tm, lambda n: float(per_model[n]["true_math_acc"]))
    fresh_comparisons = (
        _build_comparisons(vec_tm_fresh, lambda n: float(per_model[n]["fresh_unseen"]["true_math_acc"]))
        if vec_tm_fresh
        else {}
    )
    return {
        "per_model": per_model,
        "comparisons": comparisons,
        "fresh_unseen_comparisons": fresh_comparisons,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Full GSM8K test-1319 strict-FP32 eval for Phase D Stage 3 checkpoints")
    ap.add_argument("--model-dir", required=True, help="Local NVMe path to pinned Qwen2.5-1.5B-Instruct snapshot")
    ap.add_argument("--stage3-root", default="/workspace/neuron-audit/c-attribution/phase-d/stage3_random_k")
    ap.add_argument("--dense-k2", default=DENSE_K2_DEFAULT)
    ap.add_argument("--skip-dense-k2", action="store_true", help="Explicitly omit dense_k2 from evaluation")
    ap.add_argument("--cohort150-items", default=COHORT150_DEFAULT)
    ap.add_argument("--allow-missing-cohort150", action="store_true", help="Explicitly allow missing cohort150 parity file")
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-d/test1319")
    ap.add_argument("--cache-dir", default="/root/.hf_cache")
    ap.add_argument("--hf-repo", default=PHASE_D_HF_REPO)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit (0 = full 1319)")
    ap.add_argument("--include-layer-matched", action="store_true")
    ap.add_argument("--include-gold", action="store_true")
    ap.add_argument("--skip-hf-upload", action="store_true")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    hf_token = _resolve_hf_token()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    # 1. Fast preflight: packages + tokenizer/config smoke test + dense_k2 + exact cohort150 prompt parity
    _check_extra_packages(("pyarrow", "huggingface_hub"))
    pdc.preflight_check(
        {"model_dir": args.model_dir},
        require_peft=False,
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
    print(f"[preflight] Model & tokenizer verified OK (vocab={len(tok)}, pad={tok.pad_token_id}, eos={tok.eos_token_id})")

    test_items, cohort150_ids = load_gsm8k_test1319(
        cache_dir=args.cache_dir,
        cohort150_path=args.cohort150_items,
        require_cohort150=not args.allow_missing_cohort150,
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

    # 2. Load base model ONCE in strict IEEE FP32 + eager attention (exact parity with sealed Phases A–D)
    pdc.set_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Loading Qwen2.5-1.5B-Instruct in strict FP32 + eager attention on {device} "
        f"(bs={args.batch_size}, n={len(test_items)}) ..."
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.eval()
    rm.install(model, rank=1)

    any_scorer_fail = False
    completed_walls: list[float] = []
    for idx, m in enumerate(models, start=1):
        m_dir = out_dir / m["name"]
        done_p = m_dir / "complete.json"
        sum_p = m_dir / "summary.json"
        resp_p = m_dir / "responses.jsonl"
        if done_p.is_file() and sum_p.is_file() and resp_p.is_file():
            s = json.loads(sum_p.read_text(encoding="utf-8"))
            if s.get("n") == len(test_items) and len(s.get("per_item", [])) == len(test_items):
                print(
                    f"[{idx}/{len(models)}] SKIP (done, n={s['n']}): {m['name']} "
                    f"| TM={100*s['true_math_acc']:.2f}% | len={s['tokens_mean']:.1f}"
                )
                continue
            print(
                f"[{idx}/{len(models)}] RE-RUN (existing n={s.get('n')} != requested n={len(test_items)}): {m['name']}"
            )

        m_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if m["kind"] == "base":
            with rm.off(model):
                res = pdc.eval_greedy_dual_fp32(
                    model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                    strict_invariants=False, responses_jsonl_path=resp_p,
                )
        elif m["kind"] == "lora":
            with rm.off(model):
                with pb.dense_lora_overlay(model, m["path"]):
                    res = pdc.eval_greedy_dual_fp32(
                        model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                        strict_invariants=False, responses_jsonl_path=resp_p,
                    )
        else:
            copied = _restore_exact_rewire(model, Path(m["st_path"]), Path(m["cfg_path"]), device)
            res = pdc.eval_greedy_dual_fp32(
                model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                strict_invariants=False, responses_jsonl_path=resp_p,
            )
            res["rewire_param_tensors_copied"] = copied

        wall = round(time.perf_counter() - t0, 1)
        completed_walls.append(wall)
        res["model_name"] = m["name"]
        res["group"] = m["group"]
        res["eval_wall_sec"] = wall
        res["batch_size"] = args.batch_size
        res["precision_mode"] = "strict_fp32"
        res["attn_implementation"] = "eager"

        # Automatic cohort150 subset parity audit against Stage 3's saved cohort150_greedy.json
        parity_note = ""
        if cohort150_ids and m["kind"] == "rewire":
            sub_ov = _compute_subset_metrics(res["per_item"], cohort150_ids, include=True)
            s3_ref = _load_stage3_c150_ref(stage3_root, m["rel_dir"])
            if sub_ov is not None and s3_ref is not None and sub_ov["n"] == s3_ref.get("n"):
                s3_by_id = {str(r["id"]): bool(r["true_math_correct"]) for r in s3_ref.get("per_item", [])}
                ov_rows = [r for r in res["per_item"] if str(r["id"]) in s3_by_id]
                tm_flips = sum(
                    int(bool(r["true_math_correct"]) != s3_by_id[str(r["id"])]) for r in ov_rows
                )
                delta_pp = round(100.0 * (sub_ov["true_math_acc"] - float(s3_ref["true_math_acc"])), 2)
                res["stage3_c150_parity"] = {
                    "n": sub_ov["n"],
                    "test1319_c150_tm_acc": sub_ov["true_math_acc"],
                    "stage3_c150_tm_acc": s3_ref["true_math_acc"],
                    "delta_pp": delta_pp,
                    "tm_flips": tm_flips,
                }
                parity_note = f" | c150_check={100*sub_ov['true_math_acc']:.2f}% vs s3={100*s3_ref['true_math_acc']:.2f}% (flips={tm_flips})"

        if res.get("v3_ok_tm_miss", 0) > 0:
            any_scorer_fail = True

        pdc.write_json_atomic(sum_p, res)
        pdc.write_json_atomic(
            done_p,
            {"complete": True, "n": res["n"], "batch_size": args.batch_size, "eval_wall_sec": wall},
        )
        rem = len(models) - idx
        eta_min = (float(np.mean(completed_walls)) * rem) / 60.0 if rem > 0 else 0.0
        print(
            f"[{idx}/{len(models)}] {m['name']:28s} | TM={100*res['true_math_acc']:6.2f}% ({res['true_math_correct']}/{res['n']}) "
            f"| v3={100*res['v3_acc']:6.2f}% | len={res['tokens_mean']:5.1f} | cap={res['capped']} | {wall:.1f}s"
            f"{parity_note}" + (f" | ETA~{eta_min:.0f}m" if rem > 0 else "")
        )

        # Flush rolling summary after every model & free cached CUDA blocks
        roll = _summarize_group_stats(out_dir, models, cohort150_ids=cohort150_ids)
        roll["env"] = pdc.runtime_env_info("strict_fp32")
        pdc.write_json_atomic(out_dir / "test1319_summary.json", roll)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    roll = _summarize_group_stats(out_dir, models, cohort150_ids=cohort150_ids)
    roll["env"] = pdc.runtime_env_info("strict_fp32")
    pdc.write_json_atomic(out_dir / "test1319_summary.json", roll)

    print("\n=== PAIRED TEST-1319 COMPARISONS ===")
    print(json.dumps(roll["comparisons"], indent=2))
    if roll.get("fresh_unseen_comparisons"):
        print("\n=== FRESH UNSEEN (1169-Q) COMPARISONS ===")
        print(json.dumps(roll["fresh_unseen_comparisons"], indent=2))

    if not args.skip_hf_upload:
        if hf_token:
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
        else:
            print("[WARN] No HF token found (HF_TOKEN unset and not logged in); skipped HF upload.")

    print("ALL DONE! (Pod left running — stop manually when ready.)")
    return 2 if any_scorer_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
