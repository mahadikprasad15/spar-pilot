#!/usr/bin/env python3
"""Zero-retraining full GSM8K test-1319 strict-FP32 greedy evaluation for Phase D Stage 3 checkpoints.

Lessons from experiment-lessons.md & Claude review of e56eb22 baked in:
  - Disables ``HF_HUB_ENABLE_HF_TRANSFER=0`` before importing ``huggingface_hub``.
  - Uses ``os.environ.get("HF_TOKEN") or get_token()`` (works with either env var or ``hf auth login``).
  - Keeps HF cache on local NVMe (``--cache-dir /root/.hf_cache``), NEVER ``/workspace/.cache``.
  - Verifies required packages (``pyarrow``, ``huggingface_hub``, ``torch``, ``transformers``,
    ``safetensors``), ``AutoTokenizer`` / ``AutoConfig``, regime-matched dense adapter files
    (``dense_k2`` and, with ``--include-gold``, ``dense_gold``), and exact 150/150 prompt+gold
    parity against ``cohort150`` BEFORE loading weights onto CUDA.
  - Matches sealed Phase A–D numerics: strict IEEE FP32 (``allow_tf32=False``),
    ``attn_implementation="eager"``, left-padded greedy decoding, ``cap=1024``.
  - Writes full provenance ``run_config.json`` (top-level) and ``<model>/config.json`` (per model)
    with SHA-256 digests of checkpoints/adapters, prompt template, question IDs, cap, batch size,
    and greedy args.
  - Identity-verified resume: skips a model ONLY when ``complete.json``, ``summary.json``,
    ``responses.jsonl``, and ``config.json`` exist and ``identity_sha256`` + ``n`` match exactly.
  - Smoke-to-full safe summary: ``_summarize_group_stats`` ignores stale summaries whose ``n``
    (or ``question_ids_sha256``) does not match the current evaluation set, so running
    ``--limit 10`` and then the full 1,319 run in the same ``--out-dir`` never crashes.
  - Regime-matched comparisons only: ``k2_*`` compares against ``dense_k2`` (never ``dense_gold``),
    ``gold_*`` compares against ``dense_gold`` (never ``dense_k2``). Reports both ``true_math`` and
    official ``flexible-v3`` metrics, and labels ``paired_t`` as question-sampling variance only.
  - Downloads Stage 3's ``cohort150_greedy.json`` alongside weights for automatic 150-Q parity
    checking; warns loudly if missing and aborts if flips exceed ``--max-c150-flips`` (default 15).
  - Never stops the Pod automatically.

Default model set (12 evals, ~2.5–3.5 hrs on A100-80GB @ bs=32 in strict FP32):
  - ``base`` (untuned)
  - ``dense_k2`` (checkpoint-64 LoRA)
  - ``k2_reset_l0_s42``, ``k2_reset_l0_s43``
  - ``k2_layer_norm_matched_m0`` .. ``m7``

Optional flags: ``--include-layer-matched`` (+5), ``--include-gold`` (+11: ``dense_gold`` + 2 reset_l0 + 8 lnm).
"""
from __future__ import annotations

import argparse
import hashlib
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
DENSE_GOLD_DEFAULT = (
    "/workspace/neuron-audit/restored-gold/runs/pilot-2/Qwen--Qwen2.5-1.5B-Instruct/"
    "gsm8k/train-512-seed-42/rank1-float32/pilot2-sft-fp32-l4-batch8-v1/checkpoints/checkpoint-64"
)
DENSE_OFFGRPO_DEFAULT = (
    "/workspace/neuron-audit/restored-c/imports/offline-grpo-v1/runs/offline-grpo/"
    "offline-grpo-v1-training/training/checkpoints/checkpoint-64"
)
DENSE_ONGRPO_DEFAULT = (
    "/workspace/neuron-audit/restored-gold/runs/pilot-4/Qwen--Qwen2.5-1.5B-Instruct/"
    "gsm8k/train-512-seed-42/rank1-float32/pilot4-grpo-fp32-v1-arm-v1/checkpoints/checkpoint-64"
)
DISTILL_R2_CKPT_DEFAULT = (
    "/workspace/neuron-audit/c-attribution/"
    "sparse-rewiring-production-offgrpo-phase-c-distill-r2-sparse-offgrpo-distill-r1-s42/"
    "c-attribution/sparse-rewiring/arms/sparse-offgrpo-distill-r1-s42/checkpoints/checkpoint-320"
)
COHORT150_DEFAULT = "/workspace/neuron-audit/restored-gold/plans/pilot2-sft-fp32-l4-batch8-v1/evaluation.items.json"

PROMPT_TEMPLATE = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nSolve the following problem step by step. "
    "End your response with a final line in the form #### <number>.\n\n"
    "Problem: {question}<|im_end|>\n<|im_start|>assistant\n"
)

# Mirrors pilot_eval.c_attribution_generation.GREEDY_ARGS without importing torch at module import time.
GREEDY_ARGS: dict[str, Any] = {
    "do_sample": False,
    "num_beams": 1,
    "num_return_sequences": 1,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "use_cache": True,
}


def build_prompt(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _base_model_fingerprint(model_dir: str | Path) -> dict[str, Any]:
    d = Path(model_dir)
    info: dict[str, Any] = {"model_dir": str(d)}
    for fname in ("config.json", "model.safetensors.index.json"):
        p = d / fname
        if p.is_file():
            info[f"{fname}_sha256"] = _sha256_file(p)
    return info


def _build_model_identity(
    model_spec: Mapping[str, Any],
    *,
    base_fp: Mapping[str, Any],
    question_ids_sha256: str,
    n_questions: int,
    prompt_template_sha256: str,
    cap: int,
    eos_token_id: int,
    pad_token_id: int,
    batch_size: int,
) -> dict[str, Any]:
    ident: dict[str, Any] = {
        "model_name": model_spec["name"],
        "kind": model_spec["kind"],
        "group": model_spec["group"],
        "base_model": dict(base_fp),
        "gsm8k_revision": GSM8K_REVISION,
        "n_questions": int(n_questions),
        "question_ids_sha256": question_ids_sha256,
        "prompt_template_sha256": prompt_template_sha256,
        "cap": int(cap),
        "eos_token_id": int(eos_token_id),
        "pad_token_id": int(pad_token_id),
        "batch_size": int(batch_size),
        "precision_mode": "strict_fp32",
        "attn_implementation": "eager",
        "padding": "left",
        "greedy_args": dict(GREEDY_ARGS),
        "scorers": ["gsm8k_flexible_v3", "true_math_last_number"],
    }
    if model_spec["kind"] == "lora":
        ad = Path(model_spec["path"])
        ident["adapter_dir"] = str(ad)
        ident["adapter_config_sha256"] = _sha256_file(ad / "adapter_config.json")
        ident["adapter_weights_sha256"] = _sha256_file(ad / "adapter_model.safetensors")
    elif model_spec["kind"] == "rewire":
        ident["rel_dir"] = model_spec["rel_dir"]
        ident["rewire_state_path"] = model_spec["st_path"]
        ident["rewire_config_path"] = model_spec["cfg_path"]
        ident["rewire_state_sha256"] = _sha256_file(model_spec["st_path"])
        ident["rewire_config_sha256"] = _sha256_file(model_spec["cfg_path"])
    elif model_spec["kind"] == "rewire_sealed":
        ident["rewire_state_path"] = model_spec["st_path"]
        ident["rewire_state_sha256"] = _sha256_file(model_spec["st_path"])
    return ident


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


def _download_stage3_file(
    d: Path,
    rel_dir: str,
    fname: str,
    *,
    cache_dir: str,
    hf_repo: str,
    hf_token: str | None,
) -> Path:
    from huggingface_hub import hf_hub_download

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
    return target


def _ensure_stage3_ckpt(
    local_root: Path,
    rel_dir: str,
    *,
    cache_dir: str,
    hf_repo: str,
    hf_token: str | None,
    fetch_c150: bool = True,
) -> tuple[Path, Path]:
    """Return (safetensors_path, config_json_path), downloading weights, config, and
    ``cohort150_greedy.json`` (best-effort with loud warning) from HF if absent locally.
    """
    d = local_root / rel_dir
    st = d / "final_rewire_state.safetensors"
    cfg = d / "config.json"
    c150 = d / "cohort150_greedy.json"

    for fname, p in (("final_rewire_state.safetensors", st), ("config.json", cfg)):
        if not (p.is_file() and p.stat().st_size > 0):
            _download_stage3_file(d, rel_dir, fname, cache_dir=cache_dir, hf_repo=hf_repo, hf_token=hf_token)
    if st.stat().st_size == 0 or cfg.stat().st_size == 0:
        raise RuntimeError(f"Empty checkpoint file under {d}")

    if fetch_c150 and not (c150.is_file() and c150.stat().st_size > 0):
        try:
            _download_stage3_file(
                d, rel_dir, "cohort150_greedy.json", cache_dir=cache_dir, hf_repo=hf_repo, hf_token=hf_token
            )
        except Exception as exc:
            print(f"[WARN] Could not fetch cohort150_greedy.json for {rel_dir} ({exc}); Stage 3 parity check will be marked missing_ref.")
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


def _restore_sealed_rewire(model: Any, st_path: Path, device: Any) -> int:
    """Restore a sealed Phase A–C ``rewire_state.safetensors`` checkpoint (exact mask + reads)."""
    import torch
    from safetensors.torch import load_file
    from pilot_eval import rewire_module as rm

    sd = load_file(str(st_path))
    active_by_layer = _active_by_layer_from_state_dict(sd)
    if not active_by_layer:
        raise ValueError(f"{st_path}: 0 active neurons found in rewire_log_alpha")

    rm.set_gate(model, None)
    mods = rm.modules(model)
    for mod in mods:
        mod.enabled = True
    params = {k: v for k, v in model.named_parameters() if "rewire_" in k}
    expected = 5 * len(mods)
    if len(params) != expected:
        raise RuntimeError(f"Expected {expected} rewire parameters on model, found {len(params)}")

    copied = 0
    missing_keys: list[str] = []
    with torch.no_grad():
        for k, param in params.items():
            if k not in sd:
                missing_keys.append(k)
                continue
            t = sd[k]
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f"{st_path}: shape mismatch for {k}: {tuple(t.shape)} vs {tuple(param.shape)}")
            param.copy_(t.to(device=device, dtype=param.dtype))
            copied += 1
    if missing_keys or copied != expected:
        raise RuntimeError(f"{st_path}: copied {copied}/{expected} rewire tensors (missing={missing_keys[:5]})")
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


def _check_lora_dir(path_str: str, label: str, skip_flag: str) -> Path:
    d = Path(path_str)
    if not ((d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file()):
        raise FileNotFoundError(
            f"{label} adapter incomplete or missing at {path_str!r} "
            f"(expected adapter_config.json + adapter_model.safetensors; pass {skip_flag} to omit)"
        )
    return d


def _build_manifest(args: argparse.Namespace) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = [
        {"name": "base", "kind": "base", "group": "ref", "regime": "shared"},
    ]
    if not args.skip_dense_k2:
        d = _check_lora_dir(args.dense_k2, "dense_k2", "--skip-dense-k2")
        models.append({"name": "dense_k2", "kind": "lora", "group": "ref", "regime": "k2", "path": str(d)})
    for sd in ("s42", "s43"):
        models.append({
            "name": f"k2_reset_l0_{sd}", "kind": "rewire", "group": "k2_reset_l0", "regime": "k2",
            "rel_dir": f"reset_l0/k2_{sd}",
        })
    for m in range(8):
        models.append({
            "name": f"k2_layer_norm_matched_m{m}", "kind": "rewire", "group": "k2_lnm", "regime": "k2",
            "rel_dir": f"draws/k2_layer_norm_matched_m{m}",
        })
    if args.include_layer_matched:
        for m in range(5):
            models.append({
                "name": f"k2_layer_matched_m{m}", "kind": "rewire", "group": "k2_lm", "regime": "k2",
                "rel_dir": f"draws/k2_layer_matched_m{m}",
            })
    if args.include_gold:
        if not args.skip_dense_gold:
            dg = _check_lora_dir(args.dense_gold, "dense_gold", "--skip-dense-gold")
            models.append({"name": "dense_gold", "kind": "lora", "group": "ref", "regime": "gold", "path": str(dg)})
        for sd in ("s42", "s43"):
            models.append({
                "name": f"gold_reset_l0_{sd}", "kind": "rewire", "group": "gold_reset_l0", "regime": "gold",
                "rel_dir": f"reset_l0/gold_{sd}",
            })
        for m in range(8):
            models.append({
                "name": f"gold_layer_norm_matched_m{m}", "kind": "rewire", "group": "gold_lnm", "regime": "gold",
                "rel_dir": f"draws/gold_layer_norm_matched_m{m}",
            })
    if getattr(args, "include_grpo_refs", False):
        if getattr(args, "dense_offgrpo", None):
            d_off = _check_lora_dir(args.dense_offgrpo, "dense_offgrpo", "(omit --include-grpo-refs)")
            models.append({"name": "dense_offgrpo", "kind": "lora", "group": "grpo_ref", "regime": "grpo", "path": str(d_off)})
        ongrpo_p = getattr(args, "dense_ongrpo", None)
        if ongrpo_p and (Path(ongrpo_p) / "adapter_model.safetensors").is_file():
            models.append({"name": "dense_ongrpo", "kind": "lora", "group": "grpo_ref", "regime": "grpo", "path": str(ongrpo_p)})
        elif ongrpo_p:
            print(f"[WARN] dense_ongrpo adapter not found at {ongrpo_p}; skipping dense_ongrpo")
        d2_ckpt = getattr(args, "distill_r2_ckpt", None)
        if d2_ckpt:
            p_st = Path(d2_ckpt) / "rewire_state.safetensors" if Path(d2_ckpt).is_dir() else Path(d2_ckpt)
            if not p_st.is_file():
                raise FileNotFoundError(f"distill_r2 rewire_state.safetensors not found at {p_st}")
            models.append({
                "name": "offgrpo_distill_r2_4n", "kind": "rewire_sealed", "group": "grpo_sparse",
                "regime": "grpo", "st_path": str(p_st),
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
        "paired_se_pp_q_only": round(100.0 * se_q, 3),
        "paired_t_q_only": round(t_stat, 3),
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
    expected_n: int | None = None,
    expected_qids_sha256: str | None = None,
    cohort150_ids: set[str] | None = None,
) -> dict[str, Any]:
    per_model: dict[str, dict[str, Any]] = {}
    skipped_stale: dict[str, str] = {}
    vec_tm: dict[str, np.ndarray] = {}
    vec_v3: dict[str, np.ndarray] = {}
    vec_tm_fresh: dict[str, np.ndarray] = {}
    vec_v3_fresh: dict[str, np.ndarray] = {}
    c150_set = cohort150_ids or set()

    for m in models:
        s_p = out_dir / m["name"] / "summary.json"
        if not s_p.is_file():
            continue
        s = json.loads(s_p.read_text(encoding="utf-8"))
        per_item = s.get("per_item", [])
        if expected_n is not None and (s.get("n") != expected_n or len(per_item) != expected_n):
            skipped_stale[m["name"]] = f"n={s.get('n')} (per_item={len(per_item)}) != expected {expected_n}"
            continue
        if (s.get("stage3_c150_parity") or {}).get("status") == "drift_abort":
            skipped_stale[m["name"]] = "stage3_c150_parity drift_abort"
            continue
        exp_isha = m.get("identity_sha256")
        if exp_isha and s.get("identity_sha256") and s.get("identity_sha256") != exp_isha:
            skipped_stale[m["name"]] = f"summary identity_sha256 mismatch ({str(s.get('identity_sha256'))[:8]} != {exp_isha[:8]})"
            continue
        if expected_qids_sha256 is not None:
            cfg_p = out_dir / m["name"] / "config.json"
            if cfg_p.is_file():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                got_qsha = cfg.get("identity", {}).get("question_ids_sha256")
                if got_qsha and got_qsha != expected_qids_sha256:
                    skipped_stale[m["name"]] = f"question_ids_sha256 mismatch ({got_qsha[:8]} != {expected_qids_sha256[:8]})"
                    continue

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
                vec_v3_fresh[m["name"]] = np.array(
                    [int(r["v3_correct"]) for r in per_item if str(r.get("id")) not in c150_set],
                    dtype=np.float64,
                )
        if "stage3_c150_parity" in s:
            entry["stage3_c150_parity"] = s["stage3_c150_parity"]
        per_model[m["name"]] = entry
        vec_tm[m["name"]] = np.array([int(r["true_math_correct"]) for r in per_item], dtype=np.float64)
        vec_v3[m["name"]] = np.array([int(r["v3_correct"]) for r in per_item], dtype=np.float64)

    def _build_comparisons(
        v_map: Mapping[str, np.ndarray],
        acc_getter,
    ) -> dict[str, Any]:
        comps: dict[str, Any] = {}
        # Strictly regime-matched references: k2 -> dense_k2, gold -> dense_gold
        regime_specs = (
            ("k2_reset_l0", ("k2_lnm", "k2_lm"), ("base", "dense_k2"), "dense_k2"),
            ("gold_reset_l0", ("gold_lnm",), ("base", "dense_gold"), "dense_gold"),
        )
        for ref_g, cmp_groups, baselines, dense_name in regime_specs:
            ref_names = [m["name"] for m in models if m["group"] == ref_g and m["name"] in v_map]
            if ref_names:
                ref_accs = [acc_getter(n) for n in ref_names]
                ref_mat = np.stack([v_map[n] for n in ref_names], axis=0).mean(axis=0)
                for cg_name in cmp_groups:
                    c_names = [m["name"] for m in models if m["group"] == cg_name and m["name"] in v_map]
                    if not c_names:
                        continue
                    c_accs = [acc_getter(n) for n in c_names]
                    c_mat = np.stack([v_map[n] for n in c_names], axis=0).mean(axis=0)
                    comps[f"{ref_g}_vs_{cg_name}"] = _paired_comparison(ref_accs, ref_mat, c_accs, c_mat)
                for baseline in baselines:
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
                for baseline in baselines:
                    if baseline in v_map:
                        comps[f"{cg_name}_vs_{baseline}"] = _paired_comparison(
                            c_accs, c_mat, [acc_getter(baseline)], v_map[baseline]
                        )
            if dense_name in v_map and "base" in v_map:
                comps[f"{dense_name}_vs_base"] = _paired_comparison(
                    [acc_getter(dense_name)], v_map[dense_name],
                    [acc_getter("base")], v_map["base"],
                    is_single_pair=True,
                )
        # Single-pair GRPO reference comparisons (exact McNemar)
        for a_name, b_name in (
            ("dense_offgrpo", "base"),
            ("dense_ongrpo", "base"),
            ("offgrpo_distill_r2_4n", "base"),
            ("offgrpo_distill_r2_4n", "dense_offgrpo"),
        ):
            if a_name in v_map and b_name in v_map:
                comps[f"{a_name}_vs_{b_name}"] = _paired_comparison(
                    [acc_getter(a_name)], v_map[a_name],
                    [acc_getter(b_name)], v_map[b_name],
                    is_single_pair=True,
                )
        return comps

    if skipped_stale:
        print(f"[WARN] Excluded {len(skipped_stale)} stale summaries from aggregation: {skipped_stale}")

    return {
        "stats_note": (
            "paired_t_q_only / paired_se_pp_q_only reflect question-sampling variance only, NOT model/seed variance. "
            "Use exact_perm_p_two_sided (models as the unit) alongside individual model accuracies and gaps. "
            "Min possible two-sided exact_perm_p is 0.044 for 2 vs 8 and 0.095 for 2 vs 5."
        ),
        "expected_n": expected_n,
        "skipped_stale_summaries": skipped_stale,
        "per_model": per_model,
        "comparisons": _build_comparisons(vec_tm, lambda n: float(per_model[n]["true_math_acc"])),
        "comparisons_v3": _build_comparisons(vec_v3, lambda n: float(per_model[n]["v3_acc"])),
        "fresh_unseen_comparisons": (
            _build_comparisons(vec_tm_fresh, lambda n: float(per_model[n]["fresh_unseen"]["true_math_acc"]))
            if vec_tm_fresh else {}
        ),
        "fresh_unseen_comparisons_v3": (
            _build_comparisons(vec_v3_fresh, lambda n: float(per_model[n]["fresh_unseen"]["v3_acc"]))
            if vec_v3_fresh else {}
        ),
    }


def _check_resume_match(
    m_dir: Path,
    expected_identity_sha256: str,
    expected_n: int,
) -> tuple[bool, str, dict[str, Any] | None]:
    done_p = m_dir / "complete.json"
    sum_p = m_dir / "summary.json"
    resp_p = m_dir / "responses.jsonl"
    cfg_p = m_dir / "config.json"
    if not (done_p.is_file() and sum_p.is_file() and resp_p.is_file() and cfg_p.is_file()):
        return False, "missing artifact(s)", None
    try:
        s = json.loads(sum_p.read_text(encoding="utf-8"))
        saved_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        done = json.loads(done_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable JSON ({exc})", None
    if done.get("complete") is not True:
        return False, "complete.json is not complete=True", None
    if s.get("n") != expected_n or len(s.get("per_item", [])) != expected_n:
        return False, f"n={s.get('n')} != requested n={expected_n}", None
    if saved_cfg.get("identity_sha256") != expected_identity_sha256:
        return False, "config.json identity_sha256 changed", None
    if s.get("identity_sha256") != expected_identity_sha256:
        return False, "summary.json identity_sha256 mismatch (interrupted re-run or stale summary)", None
    if done.get("identity_sha256") != expected_identity_sha256:
        return False, "complete.json identity_sha256 mismatch", None
    if (s.get("stage3_c150_parity") or {}).get("status") == "drift_abort":
        return False, "previous run aborted on stage3_c150_parity drift_abort", None
    return True, "exact identity match", s


def main() -> int:
    ap = argparse.ArgumentParser(description="Full GSM8K test-1319 strict-FP32 eval for Phase D Stage 3 checkpoints")
    ap.add_argument("--model-dir", required=True, help="Local NVMe path to pinned Qwen2.5-1.5B-Instruct snapshot")
    ap.add_argument("--stage3-root", default="/workspace/neuron-audit/c-attribution/phase-d/stage3_random_k")
    ap.add_argument("--config", default=None, help="Optional phase-d-paths.json overriding dense/GRPO/cohort150 paths")
    ap.add_argument("--dense-k2", default=DENSE_K2_DEFAULT)
    ap.add_argument("--skip-dense-k2", action="store_true", help="Explicitly omit dense_k2 from evaluation")
    ap.add_argument("--dense-gold", default=DENSE_GOLD_DEFAULT)
    ap.add_argument("--skip-dense-gold", action="store_true", help="Explicitly omit dense_gold when --include-gold is set")
    ap.add_argument("--dense-offgrpo", default=DENSE_OFFGRPO_DEFAULT)
    ap.add_argument("--dense-ongrpo", default=DENSE_ONGRPO_DEFAULT)
    ap.add_argument("--distill-r2-ckpt", default=DISTILL_R2_CKPT_DEFAULT)
    ap.add_argument("--cohort150-items", default=COHORT150_DEFAULT)
    ap.add_argument("--allow-missing-cohort150", action="store_true", help="Explicitly allow missing cohort150 parity file")
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-d/test1319")
    ap.add_argument("--cache-dir", default="/root/.hf_cache")
    ap.add_argument("--hf-repo", default=PHASE_D_HF_REPO)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="Optional smoke-test limit (0 = full 1319; use separate --out-dir)")
    ap.add_argument("--max-c150-flips", type=int, default=15, help="Fail if Stage 3 cohort150 parity flips exceed this (-1 disables)")
    ap.add_argument("--include-layer-matched", action="store_true")
    ap.add_argument("--include-gold", action="store_true")
    ap.add_argument("--include-grpo-refs", action="store_true", help="Also evaluate dense_offgrpo, dense_ongrpo, and offgrpo_distill_r2_4n")
    ap.add_argument("--skip-hf-upload", action="store_true")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    if args.config:
        cfg_ov = json.loads(Path(args.config).read_text(encoding="utf-8"))
        da = cfg_ov.get("dense_adapters") or {}
        if args.dense_k2 == DENSE_K2_DEFAULT and da.get("dense_k2") and Path(da["dense_k2"]).exists():
            args.dense_k2 = da["dense_k2"]
        if args.dense_gold == DENSE_GOLD_DEFAULT and da.get("dense_gold") and Path(da["dense_gold"]).exists():
            args.dense_gold = da["dense_gold"]
        if args.dense_offgrpo == DENSE_OFFGRPO_DEFAULT and da.get("dense_offgrpo") and Path(da["dense_offgrpo"]).exists():
            args.dense_offgrpo = da["dense_offgrpo"]
        if args.dense_ongrpo == DENSE_ONGRPO_DEFAULT and da.get("dense_ongrpo") and Path(da["dense_ongrpo"]).exists():
            args.dense_ongrpo = da["dense_ongrpo"]
        if args.distill_r2_ckpt == DISTILL_R2_CKPT_DEFAULT and cfg_ov.get("distill_r2_ckpt") and Path(cfg_ov["distill_r2_ckpt"]).exists():
            args.distill_r2_ckpt = cfg_ov["distill_r2_ckpt"]
        if args.cohort150_items == COHORT150_DEFAULT and cfg_ov.get("cohort150_items") and Path(cfg_ov["cohort150_items"]).exists():
            args.cohort150_items = cfg_ov["cohort150_items"]

    hf_token = _resolve_hf_token()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)

    # 1. Fast preflight: packages + tokenizer/config + dense adapters + exact cohort150 prompt parity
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
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    print(f"[preflight] Model & tokenizer verified OK (vocab={len(tok)}, pad={pad_id}, eos={eos_id})")

    test_items, cohort150_ids = load_gsm8k_test1319(
        cache_dir=args.cache_dir,
        cohort150_path=args.cohort150_items,
        require_cohort150=not args.allow_missing_cohort150,
        hf_token=hf_token,
    )
    if args.limit > 0:
        test_items = test_items[: args.limit]
        print(f"[smoke] Limiting evaluation to first {len(test_items)} questions")

    question_ids_sha256 = _sha256_json([it["id"] for it in test_items])
    prompt_template_sha256 = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()
    base_fp = _base_model_fingerprint(args.model_dir)
    test_id_set = {it["id"] for it in test_items}
    full_c150_covered = bool(cohort150_ids) and cohort150_ids.issubset(test_id_set)

    models = _build_manifest(args)
    stage3_root = Path(args.stage3_root)
    for m in models:
        if m["kind"] == "rewire":
            st, cfg = _ensure_stage3_ckpt(
                stage3_root, m["rel_dir"],
                cache_dir=args.cache_dir, hf_repo=args.hf_repo, hf_token=hf_token,
                fetch_c150=full_c150_covered,
            )
            m["st_path"] = str(st)
            m["cfg_path"] = str(cfg)
        m["identity"] = _build_model_identity(
            m,
            base_fp=base_fp,
            question_ids_sha256=question_ids_sha256,
            n_questions=len(test_items),
            prompt_template_sha256=prompt_template_sha256,
            cap=args.cap,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            batch_size=args.batch_size,
        )
        m["identity_sha256"] = _sha256_json(m["identity"])
    print(f"[preflight] All {len(models)} models verified on disk / downloaded from HF!")

    # Persist top-level run provenance config before GPU work begins
    pdc.write_json_atomic(
        out_dir / "run_config.json",
        {
            "script": "scripts/run_phase_d_test1319_eval.py",
            "base_model": base_fp,
            "gsm8k_repo": GSM8K_DATASET_REPO,
            "gsm8k_revision": GSM8K_REVISION,
            "n_questions": len(test_items),
            "limit": args.limit,
            "question_ids_sha256": question_ids_sha256,
            "prompt_template": PROMPT_TEMPLATE,
            "prompt_template_sha256": prompt_template_sha256,
            "cap": args.cap,
            "batch_size": args.batch_size,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "precision_mode": "strict_fp32",
            "attn_implementation": "eager",
            "greedy_args": GREEDY_ARGS,
            "max_c150_flips": args.max_c150_flips,
            "cohort150_items": args.cohort150_items,
            "stage3_root": str(stage3_root),
            "models": [
                {"name": m["name"], "kind": m["kind"], "group": m["group"], "identity_sha256": m["identity_sha256"]}
                for m in models
            ],
            "env": pdc.runtime_env_info("strict_fp32"),
        },
    )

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
        sum_p = m_dir / "summary.json"
        resp_p = m_dir / "responses.jsonl"
        cfg_p = m_dir / "config.json"
        done_p = m_dir / "complete.json"

        ok_resume, reason, prev_s = _check_resume_match(m_dir, m["identity_sha256"], len(test_items))
        if ok_resume and prev_s is not None:
            print(
                f"[{idx}/{len(models)}] SKIP (verified, n={prev_s['n']}): {m['name']} "
                f"| TM={100*prev_s['true_math_acc']:.2f}% | len={prev_s['tokens_mean']:.1f}"
            )
            continue
        if done_p.exists():
            print(f"[{idx}/{len(models)}] RE-RUN ({reason}): {m['name']}")
            done_p.unlink()

        m_dir.mkdir(parents=True, exist_ok=True)
        pdc.write_json_atomic(
            cfg_p,
            {"identity": m["identity"], "identity_sha256": m["identity_sha256"]},
        )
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
        elif m["kind"] == "rewire_sealed":
            copied = _restore_sealed_rewire(model, Path(m["st_path"]), device)
            res = pdc.eval_greedy_dual_fp32(
                model, test_items, tok, batch_size=args.batch_size, cap=args.cap,
                strict_invariants=False, responses_jsonl_path=resp_p,
            )
            res["rewire_param_tensors_copied"] = copied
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
        res["identity_sha256"] = m["identity_sha256"]
        res["eval_wall_sec"] = wall
        res["batch_size"] = args.batch_size
        res["cap"] = args.cap
        res["precision_mode"] = "strict_fp32"
        res["attn_implementation"] = "eager"

        # Automatic cohort150 subset parity audit against Stage 3's saved cohort150_greedy.json
        parity_note = ""
        drift_abort: str | None = None
        if m["kind"] == "rewire":
            if not full_c150_covered:
                res["stage3_c150_parity"] = {"status": "skipped_smoke_or_missing_cohort150"}
                parity_note = " | c150_check=skipped"
            else:
                sub_ov = _compute_subset_metrics(res["per_item"], cohort150_ids, include=True)
                s3_ref = _load_stage3_c150_ref(stage3_root, m["rel_dir"])
                if sub_ov is None or s3_ref is None or sub_ov["n"] != s3_ref.get("n"):
                    res["stage3_c150_parity"] = {"status": "missing_ref"}
                    parity_note = " | c150_check=MISSING_REF!"
                    print(f"[WARN] {m['name']}: Stage 3 cohort150_greedy.json missing or mismatched — parity check NOT verified!")
                else:
                    s3_by_id = {str(r["id"]): bool(r["true_math_correct"]) for r in s3_ref.get("per_item", [])}
                    ov_rows = [r for r in res["per_item"] if str(r["id"]) in s3_by_id]
                    tm_flips = sum(
                        int(bool(r["true_math_correct"]) != s3_by_id[str(r["id"])]) for r in ov_rows
                    )
                    delta_pp = round(100.0 * (sub_ov["true_math_acc"] - float(s3_ref["true_math_acc"])), 2)
                    status = "ok"
                    if args.max_c150_flips >= 0 and tm_flips > args.max_c150_flips:
                        status = "drift_abort"
                        drift_abort = (
                            f"{m['name']}: Stage 3 cohort150 parity FAILED "
                            f"({tm_flips} flips > max_c150_flips={args.max_c150_flips}, delta={delta_pp:+.2f} pp)"
                        )
                    elif tm_flips > 0:
                        status = "minor_drift_warn"
                    res["stage3_c150_parity"] = {
                        "status": status,
                        "n": sub_ov["n"],
                        "test1319_c150_tm_acc": sub_ov["true_math_acc"],
                        "stage3_c150_tm_acc": s3_ref["true_math_acc"],
                        "delta_pp": delta_pp,
                        "tm_flips": tm_flips,
                    }
                    parity_note = (
                        f" | c150_check={100*sub_ov['true_math_acc']:.2f}% vs "
                        f"s3={100*s3_ref['true_math_acc']:.2f}% (flips={tm_flips})"
                    )

        if res.get("v3_ok_tm_miss", 0) > 0:
            any_scorer_fail = True

        pdc.write_json_atomic(sum_p, res)
        if drift_abort is not None:
            # Write summary.json for post-mortem inspection, NEVER write complete.json, and abort immediately.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise RuntimeError(drift_abort)

        pdc.write_json_atomic(
            done_p,
            {
                "complete": True,
                "n": res["n"],
                "identity_sha256": m["identity_sha256"],
                "batch_size": args.batch_size,
                "cap": args.cap,
                "eval_wall_sec": wall,
            },
        )
        rem = len(models) - idx
        eta_min = (float(np.mean(completed_walls)) * rem) / 60.0 if rem > 0 else 0.0
        print(
            f"[{idx}/{len(models)}] {m['name']:28s} | TM={100*res['true_math_acc']:6.2f}% ({res['true_math_correct']}/{res['n']}) "
            f"| v3={100*res['v3_acc']:6.2f}% | len={res['tokens_mean']:5.1f} | cap={res['capped']} | {wall:.1f}s"
            f"{parity_note}" + (f" | ETA~{eta_min:.0f}m" if rem > 0 else "")
        )

        # Flush rolling summary after every model & free cached CUDA blocks
        roll = _summarize_group_stats(
            out_dir, models,
            expected_n=len(test_items),
            expected_qids_sha256=question_ids_sha256,
            cohort150_ids=cohort150_ids,
        )
        roll["env"] = pdc.runtime_env_info("strict_fp32")
        pdc.write_json_atomic(out_dir / "test1319_summary.json", roll)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    roll = _summarize_group_stats(
        out_dir, models,
        expected_n=len(test_items),
        expected_qids_sha256=question_ids_sha256,
        cohort150_ids=cohort150_ids,
    )
    roll["env"] = pdc.runtime_env_info("strict_fp32")
    pdc.write_json_atomic(out_dir / "test1319_summary.json", roll)

    print("\n=== PAIRED TEST-1319 COMPARISONS (True-Math) ===")
    print(json.dumps(roll["comparisons"], indent=2))
    if roll.get("fresh_unseen_comparisons"):
        print("\n=== FRESH UNSEEN (1169-Q) COMPARISONS (True-Math) ===")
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
