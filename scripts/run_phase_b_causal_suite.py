"""Phase B Run 1: Unified Causal & Mechanistic Evaluation Suite (Stages B1-B5).

Closes Links 3 & 4 of the SPAR GSM8K Sparse Rewiring study and calibrates Link 5 (Phase C GRPO)
in a single ~45-50 minute A100 session by loading Qwen2.5-1.5B-Instruct ONCE and swapping
lightweight sparse checkpoints and pure-PyTorch Dense LoRA overlays in memory.

Stages (each independently resumable & cached to <out-dir>/b<k>_*.json):
  - preflight : verify all configured paths & untuned val128 CE baselines.
  - b1        : per-token Δa_j(t), 4-category firing breakdown (Prompt / Formatting / Numeric /
                Reasoning-Prose), top-5 +/- contexts, and cross-seed / Gold-vs-k2 temporal
                correlations on BOTH the shared untuned-base val128 token stream AND own targets.
  - b2        : sparse causal ablations (z_j -> 0) — Tier 1 fast CE LOO for ALL 62 survivors +
                Tier 2 batched greedy val128 evals for top LOO drivers & functional groups.
  - b3        : Dense Gold read-energy rank check + energy- & layer-matched base-clamping
                knockouts inside Dense k=2 and Dense Gold LoRA (exact sparse, sparse+aligned-25,
                and matched unaligned controls).
  - b4        : final residual-stream effective write rank (Δh_final PCA: PR, d90, d95, sparse R^2)
                across all 4 Dense arms (Dense Gold, Dense k=2, Dense Offline-GRPO, Dense Online-GRPO).
  - b5        : 5-minute greedy val128 peek at saved pre-collapse Offline-GRPO checkpoints
                (step 32, 64, 128, 256, 512) to calibrate Phase C's beta_kl and step budget.

Usage on A100 Pod (with sl-0 mounted at /workspace):
  python scripts/run_phase_b_causal_suite.py \\
      --config <optional-paths.json> \\
      --out-dir /workspace/neuron-audit/c-attribution/phase-b-causal-suite \\
      --stages all
"""
from __future__ import annotations

import argparse
import contextlib
import heapq
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import c_attribution_generation as cg  # noqa: E402
from pilot_eval import hard_concrete as hc  # noqa: E402
from pilot_eval import rewire_module as rm  # noqa: E402
from pilot_eval import sft_backend as sb  # noqa: E402

# Default sl-0 paths (verified against launch records; every path overridable via --config JSON)
DEFAULT_PATHS: dict[str, Any] = {
    "model_dir": "/workspace/neuron-audit/inputs/models/989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "val128_gold_items": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production/c-attribution/sparse-rewiring/inputs/validation.items.json",
    "val128_k2_targets": "/workspace/neuron-audit/c-attribution/sparse-rewiring-k2/stage1/val128-k2-targets.json",
    "rlens_pt": "/workspace/neuron-audit/inputs/lenses/Qwen2.5-1.5B-Instruct_rlens.pt",
    "phase_a2_k2_json": str(REPO / "notebooks" / "cache" / "phase_a2_dense_k2.json"),
    "sparse_arms": {
        "gold_r1_s42": {
            "target_kind": "gold",
            "ckpt_dir": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production/c-attribution/sparse-rewiring/runs/sparse-gold-sft-r1-1/checkpoints/checkpoint-1024",
        },
        "gold_r1_s43": {
            "target_kind": "gold",
            "ckpt_dir": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production-r1-seed43/c-attribution/sparse-rewiring/runs/sparse-gold-sft-r1-s43/checkpoints/checkpoint-1024",
        },
        "k2_r1_s42": {
            "target_kind": "k2",
            "ckpt_dir": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production-k2-scaled/c-attribution/sparse-rewiring/runs/sparse-k2-sft-r1-scaled-s42/checkpoints/checkpoint-1024",
        },
        "k2_r1_s43": {
            "target_kind": "k2",
            "ckpt_dir": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production-k2-scaled/c-attribution/sparse-rewiring/runs/sparse-k2-sft-r1-scaled-s43/checkpoints/checkpoint-1024",
        },
    },
    "dense_adapters": {
        "dense_gold": "/workspace/neuron-audit/runs/pilot-2/Qwen--Qwen2.5-1.5B-Instruct/gsm8k/train-512-seed-42/rank1-float32/pilot2-sft-fp32-l4-batch8-v1/checkpoints/checkpoint-64",
        "dense_k2": "/workspace/neuron-audit/runs/sampling-sft/sampling-sft-v1/training/l4-night-v1-train-k2/checkpoints/checkpoint-64",
        "dense_offgrpo": "/workspace/neuron-audit/imports/offline-grpo-v1/runs/offline-grpo/offline-grpo-v1-training/training/checkpoints/checkpoint-64",
        "dense_ongrpo": "/workspace/neuron-audit/runs/pilot-4/Qwen--Qwen2.5-1.5B-Instruct/gsm8k/train-512-seed-42/rank1-float32/pilot4-grpo-fp32-v1-arm-v1/checkpoints/checkpoint-64",
    },
    "offgrpo_sparse_run_dir": (
        "/workspace/neuron-audit/c-attribution/sparse-rewiring-production-offgrpo-scaled-sparse-offgrpo-r1-scaled-s42/"
        "c-attribution/sparse-rewiring/runs/sparse-offgrpo-r1-scaled-s42"
    ),
    "offgrpo_peek_steps": [32, 64, 128, 256, 512],
}

# Curated functional groups & priority LOO neurons for Stage B2 greedy ablations
B2_CURATED_PLAN: dict[str, dict[str, Any]] = {
    "gold_r1_s43": {
        "priority_loo": [
            (6, 5466), (11, 4193), (14, 7241), (19, 5606),
            (25, 734), (25, 7470), (27, 1866), (27, 3855),
        ],
        "groups": {
            "format_stopping_suppressors": [(6, 5466), (11, 4193), (14, 7241), (19, 5606)],
            "late_gsm8k_syntax_writers": [(25, 734), (25, 7470), (27, 1866), (27, 3855)],
        },
    },
    "gold_r1_s42": {
        "priority_loo": [
            (16, 5569), (6, 5466), (19, 5606), (11, 8235), (14, 3925), (27, 6214),
        ],
        "groups": {
            "format_eos_suppressors": [(6, 5466), (14, 3925), (16, 5569), (19, 5606)],
            "late_arithmetic_cues": [(11, 8235), (17, 6230), (26, 8751), (27, 6214)],
        },
    },
    "k2_r1_s42": {
        "priority_loo": [
            (18, 1900), (17, 62), (27, 5531), (27, 8276), (27, 8524),
            (17, 3727), (26, 678), (10, 3868),
        ],
        "groups": {
            "format_length_switches": [(18, 1900), (17, 62), (17, 3727), (26, 678), (10, 3868)],
            "shared_l27_hub": [(27, 5531), (27, 8276), (27, 8524)],
            "non_format_candidates": [(27, 5531), (11, 2445), (14, 1335), (17, 2421), (15, 7403)],
        },
    },
    "k2_r1_s43": {
        "priority_loo": [
            (18, 1900), (17, 62), (27, 5531), (27, 8276), (27, 8524),
            (19, 3938), (12, 7782), (19, 4499),
        ],
        "groups": {
            "format_length_switches": [(18, 1900), (17, 62), (19, 3938), (16, 8280), (16, 1842)],
            "shared_l27_hub": [(27, 5531), (27, 8276), (27, 8524)],
            "non_format_candidates": [(27, 5531), (13, 5392), (14, 2775), (19, 4499), (12, 7782)],
        },
    },
}

# ==============================================================================
# Core Pure-PyTorch Utilities (Unit-Tested on Mac CPU Before Any GPU Boot)
# ==============================================================================


def set_ieee_fp32() -> None:
    """Enforce exact IEEE FP32 precision matching sealed SPAR evaluations."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def extract_prompt_ids(item: Mapping[str, Any]) -> list[int]:
    """Extract prompt token IDs from either validation.items.json or val128-k2-targets.json rows."""
    if "prompt_ids" in item:
        return [int(x) for x in item["prompt_ids"]]
    input_ids = [int(x) for x in item["input_ids"]]
    if "prompt_tokens" in item and item["prompt_tokens"] is not None:
        return input_ids[: int(item["prompt_tokens"])]
    labels = item["labels"]
    first_sup = next((i for i, v in enumerate(labels) if int(v) != -100), len(input_ids))
    return input_ids[:first_sup]


def load_val_items_generic(path: str | Path) -> list[dict[str, Any]]:
    """Load list of items from validation.items.json (raw list) or val128-k2-targets.json (dict['items'])."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected non-empty list of validation items")
    out = []
    for idx, it in enumerate(items):
        rec = dict(it)
        rec.setdefault("id", f"item:{idx}")
        rec["input_ids"] = [int(x) for x in rec["input_ids"]]
        rec["labels"] = [int(x) for x in rec["labels"]]
        rec["prompt_ids"] = extract_prompt_ids(rec)
        out.append(rec)
    return out


# --- Style / Behavioral Text Metrics ---
_LATEX_RE = re.compile(r"(\\\[|\\\]|\\\(|\\\)|\\boxed|\\frac|\\times|\$\$)")
_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")
_CALC_RE = re.compile(r"<<[^>\n]+=[^>\n]+>>")
_HASH4_RE = re.compile(r"####\s*-?\d")
_GIVEN_RE = re.compile(r"\bgiven\b", re.IGNORECASE)
_REP_RE = re.compile(r"(\b\w+\b)(?:\s+\1){7,}", re.IGNORECASE)


def text_style_flags(text: str) -> dict[str, bool]:
    return {
        "latex": bool(_LATEX_RE.search(text)),
        "bold": bool(_BOLD_RE.search(text)),
        "calc_tag": bool(_CALC_RE.search(text)),
        "hash4": bool(_HASH4_RE.search(text)),
        "given": bool(_GIVEN_RE.search(text)),
        "repetition_loop": bool(_REP_RE.search(text)),
    }


def classify_token_str(tok_str: str, is_prompt: bool) -> str:
    """Classify each token into 4 unconfounded buckets for B1 discrimination."""
    if is_prompt:
        return "prompt"
    if not tok_str:
        return "reasoning_prose"
    # Formatting / delimiter tokens
    if any(ch in tok_str for ch in ("\n", "\r", "\\", "*", "#", "[", "]", "{", "}", ":", "<", ">")):
        return "formatting_delim"
    if "boxed" in tok_str or tok_str.strip() in ("", "---", "___"):
        return "formatting_delim"
    # Numeric / arithmetic operator tokens
    stripped = tok_str.strip()
    if stripped and all(ch in "0123456789.,+-*/=×÷$%()" for ch in stripped):
        return "numeric_op"
    return "reasoning_prose"


# --- Sparse Rewire Loading & Ablation Context ---

def load_sparse_rewire_state(model: torch.nn.Module, ckpt_dir: str | Path) -> list[dict[str, Any]]:
    """Load rewire_state.safetensors into already-installed RewireMLP modules and return binary survivors."""
    ckpt_path = Path(ckpt_dir)
    st_file = ckpt_path / "rewire_state.safetensors" if ckpt_path.is_dir() else ckpt_path
    if not st_file.is_file():
        raise FileNotFoundError(f"missing rewire checkpoint: {st_file}")
    state = load_file(str(st_file))
    mods = rm.modules(model)
    first_param = next(model.parameters())
    device, dtype = first_param.device, first_param.dtype

    # Verify rank compatibility before loading
    sample_key = next(iter(state.keys()))
    ckpt_rank = 0 if "rewire_W_" in sample_key else int(
        next(v.shape[0] for k, v in state.items() if "rewire_A_" in k)
    )
    if any(m.rank != ckpt_rank for m in mods):
        raise ValueError(f"installed RewireMLP rank {mods[0].rank} != checkpoint rank {ckpt_rank}")

    cast_state = {k: v.to(device=device, dtype=dtype) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(cast_state, strict=False)
    rewire_missing = [k for k in missing if "rewire_" in k]
    if rewire_missing or unexpected:
        raise ValueError(f"rewire load mismatch: missing={rewire_missing[:4]}, unexpected={unexpected[:4]}")
    for m in mods:
        m.enabled = True
    rm.set_gate(model, None)

    survivors: list[dict[str, Any]] = []
    for mod in mods:
        la = mod.rewire_log_alpha.detach().float().cpu()
        z_det = hc.deterministic_gate(la)
        active = torch.nonzero(z_det > 0.0, as_tuple=False).flatten().tolist()
        if not active:
            continue
        down_w = mod.down_proj.weight.detach().float().cpu()  # [hidden, intermediate]
        for idx in active:
            v_norm = float(down_w[:, int(idx)].norm().item())
            survivors.append({
                "layer": int(mod.layer),
                "idx": int(idx),
                "label": f"L{mod.layer} #{idx}",
                "log_alpha": round(float(la[idx]), 4),
                "z_det": round(float(z_det[idx]), 4),
                "v_norm": round(v_norm, 4),
            })
    return survivors


@contextlib.contextmanager
def ablate_sparse_neurons(
    model: torch.nn.Module,
    ablate: Sequence[tuple[int, int]],
):
    """Revert specific sparse neurons (layer, idx) to z_j = 0 while leaving all others at deterministic z_det."""
    mods = rm.modules(model)
    prev_gates = [m.gate for m in mods]
    by_layer: dict[int, list[int]] = {}
    for L, j in ablate:
        by_layer.setdefault(int(L), []).append(int(j))

    def _masked_gate(layer: int, log_alpha: torch.Tensor) -> torch.Tensor:
        z = rm.deterministic_gate(log_alpha)
        idxs = by_layer.get(int(layer))
        if not idxs:
            return z
        z_clone = z.clone()
        z_clone[torch.tensor(idxs, dtype=torch.long, device=z.device)] = 0.0
        return z_clone

    rm.set_gate(model, _masked_gate)
    try:
        yield model
    finally:
        for m, g in zip(mods, prev_gates):
            m.gate = g


# --- Pure-PyTorch Dense LoRA Overlay & Exact Neuron-Read Base Clamping (B3/B4) ---

_LORA_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.lora_([AB])(?:\.default)?\.weight$"
)


def compute_dense_lora_read_energy(
    adapter_dir: str | Path,
    num_layers: int | None = None,
    intermediate: int | None = None,
) -> np.ndarray:
    """Compute exact per-neuron Dense LoRA read energy ||ΔW_gate[j]||^2 + ||ΔW_up[j]||^2 [L, intermediate]."""
    ad_dir = Path(adapter_dir)
    cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    dt = load_file(str(ad_dir / "adapter_model.safetensors"))
    if num_layers is None or intermediate is None:
        max_l = -1
        inferred_inter = 0
        for k, v in dt.items():
            m = _LORA_KEY_RE.search(k)
            if m and m.group(2) == "mlp" and m.group(3) in ("gate_proj", "up_proj") and m.group(4) == "B":
                max_l = max(max_l, int(m.group(1)))
                inferred_inter = max(inferred_inter, int(v.shape[0]))
        num_layers = num_layers if num_layers is not None else (max_l + 1)
        intermediate = intermediate if intermediate is not None else inferred_inter
    energy = np.zeros((num_layers, intermediate), dtype=np.float64)
    for L in range(num_layers):
        for part in ("gate_proj", "up_proj"):
            ka = next((k for k in dt if f"layers.{L}.mlp.{part}.lora_A" in k), None)
            kb = next((k for k in dt if f"layers.{L}.mlp.{part}.lora_B" in k), None)
            if ka and kb:
                A = dt[ka].float()
                B = dt[kb].float() * scale
                G = A @ A.T
                energy[L] += ((B @ G) * B).sum(dim=-1).numpy()
    return energy


def parse_lora_adapter(adapter_dir: str | Path) -> tuple[float, dict[tuple[int, str, str], tuple[torch.Tensor, torch.Tensor]]]:
    """Load (scale, {(layer, group, proj): (A, B)}) from a standard PEFT LoRA checkpoint without importing peft."""
    ad_dir = Path(adapter_dir)
    cfg_path = ad_dir / "adapter_config.json"
    st_path = ad_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"incomplete LoRA adapter dir: {ad_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("modules_to_save"):
        raise ValueError(f"{ad_dir}: unsupported modules_to_save={cfg['modules_to_save']!r} in pure-PyTorch LoRA overlay")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    raw = load_file(str(st_path))

    parts: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
    unparsed: list[str] = []
    for k, v in raw.items():
        m = _LORA_KEY_RE.search(k)
        if not m:
            unparsed.append(k)
            continue
        key = (int(m.group(1)), m.group(2), m.group(3))
        parts.setdefault(key, {})[m.group(4)] = v
    if unparsed:
        raise ValueError(f"{st_path}: refusing adapter with unrecognized weight keys: {unparsed[:5]}")
    pairs: dict[tuple[int, str, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for key, ab in parts.items():
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"incomplete LoRA pair for {key}: {list(ab.keys())}")
        pairs[key] = (ab["A"], ab["B"])
    if not pairs:
        raise ValueError(f"no LoRA A/B weights found in {st_path}")
    return scale, pairs


@contextlib.contextmanager
def dense_lora_overlay(
    model: torch.nn.Module,
    adapter_dir: str | Path,
    *,
    knockout_mlp_reads: Mapping[int, Sequence[int]] | None = None,
):
    """Apply a PEFT LoRA checkpoint cleanly via forward hooks WITHOUT mutating base weights or needing peft.

    When ``knockout_mlp_reads={L: [j1, j2, ...]}`` is given, rows ``j`` of ``lora_B`` on both
    ``gate_proj`` and ``up_proj`` at layer ``L`` are zeroed, cleanly reverting neuron ``(L, j)``'s
    MLP read update back to the untuned base model (exact Dense analogue of ``z_{L,j} -> 0``)
    during BOTH teacher-forced forwards AND autoregressive ``generate()`` with KV-cache.
    """
    scale, pairs = parse_lora_adapter(adapter_dir)
    layers = rm._decoder_layers(model)
    first_p = next(model.parameters())
    device, dtype = first_p.device, first_p.dtype

    # Ensure any installed RewireMLP modules are OFF so only the base MLP + LoRA overlay run
    rewire_cm = rm.off(model) if any(isinstance(l.mlp, rm.RewireMLP) for l in layers) else contextlib.nullcontext()

    handles = []
    with rewire_cm:
        try:
            for (L, group, proj), (A_cpu, B_cpu) in pairs.items():
                parent = getattr(layers[L], group)
                linear = getattr(parent, proj)
                A = A_cpu.to(device=device, dtype=dtype)
                B = B_cpu.to(device=device, dtype=dtype).clone()
                if (
                    knockout_mlp_reads is not None
                    and group == "mlp"
                    and proj in ("gate_proj", "up_proj")
                    and L in knockout_mlp_reads
                ):
                    idxs = sorted({int(j) for j in knockout_mlp_reads[L]})
                    if idxs:
                        B[torch.tensor(idxs, dtype=torch.long, device=device), :] = 0.0

                def _make_hook(a_mat: torch.Tensor, b_mat: torch.Tensor, sc: float):
                    def _hook(_mod, inputs, output):
                        x = inputs[0]
                        return output + ((x @ a_mat.T) @ b_mat.T) * sc
                    return _hook

                handles.append(linear.register_forward_hook(_make_hook(A, B, scale)))
            yield model
        finally:
            for h in handles:
                h.remove()


# --- Fast Exact Validation CE & Batched Greedy Eval Helpers ---

@torch.no_grad()
def eval_val_ce(model: torch.nn.Module, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Exact token-weighted completion CE matching rewire_evaluation.evaluate_validation_ce."""
    device = next(model.parameters()).device
    total_tokens = sum(sum(1 for tok in it["labels"][1:] if int(tok) != -100) for it in items)
    if total_tokens <= 0:
        raise ValueError("zero supervised completion tokens")
    model.eval()
    ce_sum = 0.0
    for it in items:
        inp = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
        lbl = torch.tensor([it["labels"]], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        loss = sb.completion_loss(out, lbl, num_items_in_batch=total_tokens)
        ce_sum += float(loss.item())
    return {
        "val_ce": round(ce_sum, 6),
        "num_examples": len(items),
        "total_supervised_tokens": int(total_tokens),
    }


@torch.no_grad()
def eval_val_greedy(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 32,
    cap: int = cg.CAP,
    return_sequences: bool = False,
) -> dict[str, Any]:
    """Batched greedy eval on val128 with exact flexible_v3 scoring + style flags."""
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    model.eval()

    per_item: list[dict[str, Any]] = []
    sequences: list[dict[str, Any]] = []
    style_totals = Counter()
    lengths: list[int] = []
    n_correct = 0
    n_capped = 0

    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        prompts = [it["prompt_ids"] for it in chunk]
        gens = cg.greedy(model, prompts, pad_token_id=pad_id, eos_token_id=eos_id, cap=cap)
        for it, gen in zip(chunk, gens):
            content_ids = gen["content_token_ids"]
            gen_ids = gen["generated_token_ids"]
            text = tokenizer.decode(content_ids, skip_special_tokens=True)
            capped = gen["stop_reason"] == "cap"
            scored = cg.score(text, it["gold"], capped=capped)
            correct = bool(scored["reward"])
            n_tok = len(content_ids)
            flags = text_style_flags(text)

            n_correct += int(correct)
            n_capped += int(capped)
            lengths.append(n_tok)
            for k, v in flags.items():
                if v:
                    style_totals[k] += 1
            per_item.append({
                "id": it["id"],
                "correct": correct,
                "tokens": n_tok,
                "capped": capped,
                **flags,
            })
            if return_sequences:
                full_ids = list(it["prompt_ids"]) + list(gen_ids)
                p_len = len(it["prompt_ids"])
                sequences.append({
                    "id": it["id"],
                    "gold": it["gold"],
                    "prompt_ids": list(it["prompt_ids"]),
                    "prompt_tokens": p_len,
                    "input_ids": full_ids,
                    "labels": [-100] * p_len + full_ids[p_len:],
                })

    n = len(items)
    res: dict[str, Any] = {
        "questions": n,
        "correct": n_correct,
        "accuracy": round(n_correct / max(n, 1), 6),
        "tokens_mean": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "tokens_median": round(float(np.median(lengths)), 1) if lengths else 0.0,
        "capped": n_capped,
        "style_counts": {k: int(style_totals[k]) for k in ("latex", "bold", "calc_tag", "hash4", "given", "repetition_loop")},
        "per_item": per_item,
    }
    if return_sequences:
        res["sequences"] = sequences
    return res


# ==============================================================================
# Stage B1: Per-Token Δa_j(t), 4-Category Breakdown & Temporal Twin Correlations
# ==============================================================================


@torch.no_grad()
def collect_per_token_shifts(
    model: torch.nn.Module,
    survivors: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    top_contexts: int = 5,
    context_window: int = 12,
    return_flat_matrix: bool = False,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    """Paired base (rm.off) vs rewired forward passes collecting full per-token Δa_j(t).

    Covers ALL positions (both prompt and answer) with exact 4-category breakdown:
      prompt | formatting_delim | numeric_op | reasoning_prose.
    Optionally returns the flat [T_total, N_surv] Δa matrix (float32) for temporal correlations.
    """
    device = next(model.parameters()).device
    mods = rm.modules(model)
    mod_by_layer = {int(m.layer): m for m in mods}

    surv_list = list(survivors)
    by_layer: dict[int, list[tuple[int, int]]] = {}  # layer -> [(global_col, neuron_idx)]
    for col_idx, s in enumerate(surv_list):
        by_layer.setdefault(int(s["layer"]), []).append((col_idx, int(s["idx"])))

    idx_tensors = {
        L: torch.tensor([n_idx for _, n_idx in pairs], dtype=torch.long, device=device)
        for L, pairs in by_layer.items()
    }

    CATS = ("prompt", "formatting_delim", "numeric_op", "reasoning_prose")
    stats = [
        {
            "n_tokens": 0,
            "n_answer_tokens": 0,
            "sum_delta": 0.0,
            "sum_abs_delta": 0.0,
            "ans_sum_delta": 0.0,
            "ans_sum_abs_delta": 0.0,
            "n_pos": 0,
            "n_neg": 0,
            "ans_n_pos": 0,
            "ans_n_neg": 0,
            "cat_n": {c: 0 for c in CATS},
            "cat_sum": {c: 0.0 for c in CATS},
            "cat_abs": {c: 0.0 for c in CATS},
            "top_pos": [],
            "top_neg": [],
        }
        for _ in surv_list
    ]
    flat_chunks: list[np.ndarray] = []

    captured: dict[int, torch.Tensor] = {}

    def _make_hook(layer_id: int):
        idx_t = idx_tensors[layer_id]
        def _hook(module: rm.RewireMLP, inputs, _output):
            gate, up = module.pre_activations(inputs[0])
            captured[layer_id] = (module.act_fn(gate) * up)[0, :, idx_t].detach().to(torch.float32)
        return _hook

    hooks = [mod_by_layer[L].register_forward_hook(_make_hook(L)) for L in by_layer]
    prev_gates = [m.gate for m in mods]
    rm.set_gate(model, None)
    model.eval()

    try:
        for it in items:
            input_ids = it["input_ids"]
            labels = it["labels"]
            T = len(input_ids)
            if T < 2:
                continue
            p_len = int(it.get("prompt_tokens") or len(it["prompt_ids"]))
            x_in = torch.tensor([input_ids], dtype=torch.long, device=device)

            captured.clear()
            with rm.off(model):
                _ = model(input_ids=x_in, use_cache=False)
            base_acts = {L: captured[L].clone() for L in by_layer}

            captured.clear()
            _ = model(input_ids=x_in, use_cache=False)
            rew_acts = {L: captured[L] for L in by_layer}

            # Classify every token position t = 0..T-2 (predicting token t+1)
            pos_cats = []
            for t in range(T - 1):
                is_prompt = (t + 1) < p_len or int(labels[t + 1]) == -100
                tok_str = "" if is_prompt else tokenizer.decode([input_ids[t + 1]])
                pos_cats.append(classify_token_str(tok_str, is_prompt=is_prompt))
            is_ans_mask = np.array([c != "prompt" for c in pos_cats], dtype=bool)
            cat_masks = {c: np.array([pc == c for pc in pos_cats], dtype=bool) for c in CATS}

            item_delta = np.zeros((T - 1, len(surv_list)), dtype=np.float32) if return_flat_matrix else None

            for L, pairs in by_layer.items():
                delta_L = (rew_acts[L][: T - 1] - base_acts[L][: T - 1]).cpu().numpy()  # [T-1, k]
                for local_k, (global_col, _) in enumerate(pairs):
                    d = delta_L[:, local_k]
                    if item_delta is not None:
                        item_delta[:, global_col] = d
                    st = stats[global_col]
                    st["n_tokens"] += int(d.size)
                    st["sum_delta"] += float(d.sum())
                    st["sum_abs_delta"] += float(np.abs(d).sum())
                    st["n_pos"] += int((d > 0).sum())
                    st["n_neg"] += int((d < 0).sum())

                    if is_ans_mask.any():
                        da = d[is_ans_mask]
                        st["n_answer_tokens"] += int(da.size)
                        st["ans_sum_delta"] += float(da.sum())
                        st["ans_sum_abs_delta"] += float(np.abs(da).sum())
                        st["ans_n_pos"] += int((da > 0).sum())
                        st["ans_n_neg"] += int((da < 0).sum())

                    for c in CATS:
                        m = cat_masks[c]
                        if m.any():
                            dc = d[m]
                            st["cat_n"][c] += int(dc.size)
                            st["cat_sum"][c] += float(dc.sum())
                            st["cat_abs"][c] += float(np.abs(dc).sum())

                    # Track top positive & negative firing contexts on ANSWER positions (fallback all)
                    cand_idx = np.nonzero(is_ans_mask)[0] if is_ans_mask.any() else np.arange(T - 1)
                    d_cand = d[cand_idx]
                    max_local = int(np.argmax(d_cand))
                    min_local = int(np.argmin(d_cand))
                    for is_pos, loc_i in ((True, max_local), (False, min_local)):
                        t_abs = int(cand_idx[loc_i])
                        val = float(d[t_abs])
                        score = val if is_pos else -val
                        heap = st["top_pos"] if is_pos else st["top_neg"]
                        if len(heap) < top_contexts or score > heap[0][0]:
                            lo = max(0, t_abs - context_window)
                            hi = min(T, t_abs + 4)
                            ctx = tokenizer.decode(input_ids[lo : t_abs + 1]) + " ▶ " + tokenizer.decode(input_ids[t_abs + 1 : hi])
                            entry = (score, str(it["id"]), t_abs, pos_cats[t_abs], ctx)
                            if len(heap) < top_contexts:
                                heapq.heappush(heap, entry)
                            else:
                                heapq.heapreplace(heap, entry)

            if item_delta is not None:
                # Restrict temporal-correlation matrix to ANSWER positions (avoids 128x prompt boilerplate inflation)
                ans_rows = item_delta[is_ans_mask] if is_ans_mask.any() else item_delta
                flat_chunks.append(ans_rows)
    finally:
        for h in hooks:
            h.remove()
        for m, g in zip(mods, prev_gates):
            m.gate = g

    out_rows: list[dict[str, Any]] = []
    for s, st in zip(surv_list, stats):
        nt = max(st["n_tokens"], 1)
        na = max(st["n_answer_tokens"], 1)
        vn = float(s.get("v_norm", 1.0))
        mean_all = st["sum_delta"] / nt
        abs_all = st["sum_abs_delta"] / nt
        mean_ans = st["ans_sum_delta"] / na
        abs_ans = st["ans_sum_abs_delta"] / na
        by_cat = {}
        for c in CATS:
            cn = max(st["cat_n"][c], 1)
            by_cat[c] = {
                "n": st["cat_n"][c],
                "mean_delta": round(st["cat_sum"][c] / cn, 4),
                "mean_abs_delta": round(st["cat_abs"][c] / cn, 4),
            }
        out_rows.append({
            **s,
            "all_tokens": {
                "n": st["n_tokens"],
                "mean_delta": round(mean_all, 4),
                "mean_abs_delta": round(abs_all, 4),
                "frac_pos": round(st["n_pos"] / nt, 4),
                "frac_neg": round(st["n_neg"] / nt, 4),
                "eff_signed": round(mean_all * vn, 4),
                "eff_abs": round(abs_all * vn, 4),
            },
            "answer_tokens": {
                "n": st["n_answer_tokens"],
                "mean_delta": round(mean_ans, 4),
                "mean_abs_delta": round(abs_ans, 4),
                "frac_pos": round(st["ans_n_pos"] / na, 4),
                "frac_neg": round(st["ans_n_neg"] / na, 4),
                "eff_signed": round(mean_ans * vn, 4),
                "eff_abs": round(abs_ans * vn, 4),
                "active_pole": "+v" if mean_ans >= 0.0 else "-v",
            },
            "by_category": by_cat,
            "top_pos_contexts": [
                {"delta": round(sc, 4), "item_id": iid, "pos": pos, "cat": cat, "context": ctx}
                for sc, iid, pos, cat, ctx in sorted(st["top_pos"], reverse=True)
            ],
            "top_neg_contexts": [
                {"delta": round(-sc, 4), "item_id": iid, "pos": pos, "cat": cat, "context": ctx}
                for sc, iid, pos, cat, ctx in sorted(st["top_neg"], reverse=True)
            ],
        })

    flat_mat = np.concatenate(flat_chunks, axis=0) if (return_flat_matrix and flat_chunks) else None
    return out_rows, flat_mat


def temporal_corr_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact Pearson correlation matrix [N_a, N_b] between per-token activation shift matrices [T, N_a] & [T, N_b]."""
    Ac = A.astype(np.float64) - A.mean(axis=0, keepdims=True)
    Bc = B.astype(np.float64) - B.mean(axis=0, keepdims=True)
    An = Ac / (np.linalg.norm(Ac, axis=0, keepdims=True) + 1e-12)
    Bn = Bc / (np.linalg.norm(Bc, axis=0, keepdims=True) + 1e-12)
    return (An.T @ Bn).astype(np.float32)


# ==============================================================================
# Stage B4: Final-Layer Effective Write Rank (Δh_final PCA / PR / Sparse R^2)
# ==============================================================================


@torch.no_grad()
def measure_final_hidden_effective_rank(
    model: torch.nn.Module,
    adapter_dir: str | Path,
    items: Sequence[Mapping[str, Any]],
    *,
    sparse_subspace_basis: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact Δh_final(t) = h_dense(t) - h_base(t) covariance, PR, d90, d95, and sparse R^2."""
    device = next(model.parameters()).device
    layers = rm._decoder_layers(model)
    last_layer = layers[-1]
    hidden_dim = int(model.config.hidden_size)

    captured_h: list[torch.Tensor] = []

    def _cap_hook(_mod, _inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured_h.append(h[0].detach().to(torch.float32))

    # Collect base h_final per item first (with RewireMLP OFF if installed)
    rewire_off = rm.off(model) if any(isinstance(l.mlp, rm.RewireMLP) for l in layers) else contextlib.nullcontext()
    base_hs: list[torch.Tensor] = []
    ans_slices: list[torch.Tensor] = []

    h_handle = last_layer.register_forward_hook(_cap_hook)
    model.eval()
    try:
        with rewire_off:
            for it in items:
                input_ids = it["input_ids"]
                labels = it["labels"]
                p_len = int(it.get("prompt_tokens") or len(it["prompt_ids"]))
                ans_pos = [t for t in range(len(input_ids) - 1) if (t + 1) >= p_len and int(labels[t + 1]) != -100]
                if not ans_pos:
                    ans_pos = list(range(len(input_ids)))
                captured_h.clear()
                _ = model(input_ids=torch.tensor([input_ids], dtype=torch.long, device=device), use_cache=False)
                pos_t = torch.tensor(ans_pos, dtype=torch.long, device=device)
                base_hs.append(captured_h[0][pos_t].cpu())
                ans_slices.append(pos_t.cpu())

        # Now run with Dense LoRA overlay ON and accumulate exact covariance C = Σ Δh Δh^T
        cov = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64)
        total_tok = 0
        total_sq_norm = 0.0
        proj_sq_norm = 0.0
        Q = sparse_subspace_basis.double() if sparse_subspace_basis is not None else None  # [d, r]

        with dense_lora_overlay(model, adapter_dir):
            for it, h_base_cpu, pos_cpu in zip(items, base_hs, ans_slices):
                captured_h.clear()
                _ = model(input_ids=torch.tensor([it["input_ids"]], dtype=torch.long, device=device), use_cache=False)
                h_dense_cpu = captured_h[0][pos_cpu.to(device)].cpu()
                dh = (h_dense_cpu - h_base_cpu).double()  # [t_ans, d]
                cov += dh.T @ dh
                total_tok += int(dh.shape[0])
                total_sq_norm += float(dh.pow(2).sum().item())
                if Q is not None:
                    proj_sq_norm += float((dh @ Q).pow(2).sum().item())
    finally:
        h_handle.remove()

    eigvals = torch.linalg.eigvalsh(cov / max(total_tok, 1)).clamp(min=0.0).flip(0).numpy()
    s1 = float(eigvals.sum())
    s2 = float(np.square(eigvals).sum())
    pr = (s1 * s1) / max(s2, 1e-18)
    cum = np.cumsum(eigvals) / max(s1, 1e-18)
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    rms_shift = math.sqrt(total_sq_norm / max(total_tok, 1))

    out = {
        "n_answer_tokens": total_tok,
        "rms_delta_h_norm": round(rms_shift, 4),
        "participation_ratio": round(float(pr), 2),
        "d90": d90,
        "d95": d95,
        "top10_var_frac": [round(float(x / max(s1, 1e-18)), 4) for x in eigvals[:10]],
    }
    if Q is not None:
        out["sparse_r2_explained"] = round(proj_sq_norm / max(total_sq_norm, 1e-18), 4)
    return out


# ==============================================================================
# Stage B3 Helper: Build Energy- & Layer-Matched Knockout Controls On-The-Fly
# ==============================================================================


def build_energy_matched_dense_knockout(
    energy: np.ndarray,
    sparse_keys: Sequence[tuple[int, int]],
    down_by_layer: Mapping[int, torch.Tensor],
    rlens_mats: Mapping[int, torch.Tensor] | None = None,
    *,
    final_layer: int = 27,
    n_aligned: int = 25,
) -> dict[str, Any]:
    """Build exact-sparse, aligned-25, and energy-/layer-matched unaligned controls from Dense LoRA energy."""
    num_layers, inter = energy.shape
    flat = energy.ravel()
    order = np.argsort(-flat)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, flat.size + 1)
    rank_grid = ranks.reshape(num_layers, inter)

    sparse_set = {(int(L), int(j)) for L, j in sparse_keys}
    sparse_ranks = [
        {"layer": L, "idx": j, "label": f"L{L} #{j}", "dense_rank": int(rank_grid[L, j]), "energy": round(float(energy[L, j]), 6)}
        for L, j in sorted(sparse_set)
    ]

    # Top-200 non-sparse pool
    top200 = []
    for rk, flat_idx in enumerate(order[:200], start=1):
        L, j = divmod(int(flat_idx), inter)
        top200.append({
            "rank": rk, "layer": int(L), "idx": int(j), "energy": float(energy[L, j]),
            "in_sparse": (int(L), int(j)) in sparse_set,
        })

    def _transport(L: int, j: int) -> torch.Tensor:
        v = down_by_layer[L][:, j].float()
        if rlens_mats is None or L == final_layer or L not in rlens_mats:
            return v
        return rlens_mats[L].float() @ v

    # Sparse subspace orthonormal basis Q_sparse
    S_mat = torch.stack([_transport(L, j) for L, j in sorted(sparse_set)], dim=0)
    Q_s, _, _ = torch.linalg.svd(S_mat.T, full_matrices=False)

    # 1. Build energy- & layer-matched control for the exact sparse set FIRST so it can be strictly excluded
    #    from aligned_25 and control_25 (guarantees all 6 pairwise set intersections are strictly empty).
    used_ex = set(sparse_set)
    control_exact = []
    for L, j in sorted(sparse_set):
        target_e = float(energy[L, j])
        layer_e = energy[L]
        diffs = np.abs(layer_e - target_e)
        cand_order = np.argsort(diffs)
        pick_j = next(int(c) for c in cand_order if (L, int(c)) not in used_ex)
        used_ex.add((L, pick_j))
        control_exact.append({"layer": L, "idx": pick_j, "energy": float(energy[L, pick_j])})
    control_exact_set = {(r["layer"], r["idx"]) for r in control_exact}

    # 2. Score remaining non-sparse, non-exact-control Dense Top-200 neurons against the sparse subspace
    excluded_base = sparse_set | control_exact_set
    pool_200 = [r for r in top200 if (r["layer"], r["idx"]) not in excluded_base]
    for r in pool_200:
        u = _transport(r["layer"], r["idx"])
        u = u / (u.norm() + 1e-8)
        r["sub_cos"] = float((u @ Q_s).norm().item())

    aligned = sorted(pool_200, key=lambda r: -r["sub_cos"])[:n_aligned]
    aligned_set = {(r["layer"], r["idx"]) for r in aligned}
    used = excluded_base | aligned_set
    control_aligned = []
    for a in aligned:
        cands = [r for r in pool_200 if (r["layer"], r["idx"]) not in used]
        same_l = [r for r in cands if r["layer"] == a["layer"]]
        pool = same_l if same_l else cands
        pick = min(pool, key=lambda r: (r["sub_cos"] + 0.0015 * abs(r["rank"] - a["rank"])))
        used.add((pick["layer"], pick["idx"]))
        control_aligned.append(pick)
    control_aligned_set = {(r["layer"], r["idx"]) for r in control_aligned}

    # Hard invariant: all 6 pairwise intersections among the 4 sets must be strictly empty
    four_sets = [
        ("exact_sparse", sparse_set),
        ("exact_sparse_control", control_exact_set),
        ("aligned_25", aligned_set),
        ("control_25", control_aligned_set),
    ]
    for i_a in range(len(four_sets)):
        for i_b in range(i_a + 1, len(four_sets)):
            na, sa = four_sets[i_a]
            nb, sb_set = four_sets[i_b]
            overlap = sa & sb_set
            if overlap:
                raise AssertionError(f"B3 knockout sets {na} and {nb} overlap: {sorted(overlap)[:5]}")

    return {
        "sparse_ranks": sorted(sparse_ranks, key=lambda x: x["dense_rank"]),
        "sparse_in_top30": sum(1 for x in sparse_ranks if x["dense_rank"] <= 30),
        "sparse_in_top100": sum(1 for x in sparse_ranks if x["dense_rank"] <= 100),
        "sparse_median_rank": int(np.median([x["dense_rank"] for x in sparse_ranks])) if sparse_ranks else None,
        "exact_sparse": [[L, j] for L, j in sorted(sparse_set)],
        "exact_sparse_control": [[r["layer"], r["idx"]] for r in control_exact],
        "aligned_25": [[r["layer"], r["idx"], r["rank"], round(r["sub_cos"], 4)] for r in aligned],
        "control_25": [[r["layer"], r["idx"], r["rank"], round(r["sub_cos"], 4)] for r in control_aligned],
        "aligned_mean_energy": round(float(np.mean([r["energy"] for r in aligned])), 6),
        "control_mean_energy": round(float(np.mean([r["energy"] for r in control_aligned])), 6),
        "aligned_mean_sub_cos": round(float(np.mean([r["sub_cos"] for r in aligned])), 4),
        "control_mean_sub_cos": round(float(np.mean([r["sub_cos"] for r in control_aligned])), 4),
    }


def _to_layer_dict(pairs: Sequence[Sequence[int]]) -> dict[int, list[int]]:
    grouped: dict[int, set[int]] = {}
    for item in pairs:
        grouped.setdefault(int(item[0]), set()).add(int(item[1]))
    return {L: sorted(idxs) for L, idxs in sorted(grouped.items())}


def _stage_is_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("complete") is True


# ==============================================================================
# Orchestrator: Runs Preflight + Stages B1 -> B5 with Resumable Checkpointing
# ==============================================================================


def run_suite(
    cfg: Mapping[str, Any],
    out_dir: Path,
    stages: set[str],
    *,
    batch_size: int = 32,
    cap: int = cg.CAP,
    force: bool = False,
    model_and_tokenizer: tuple[torch.nn.Module, Any] | None = None,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_ieee_fp32()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.time()

    if model_and_tokenizer is not None:
        model, tokenizer = model_and_tokenizer
        device = next(model.parameters()).device
        model.eval()
    else:
        model_dir = Path(cfg["model_dir"])
        print(f"[Phase B] Loading tokenizer & base model ONCE from {model_dir} (FP32 IEEE)...")
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()

    try:
        rm.modules(model)
    except ValueError:
        rm.install(model, rank=1)
    for m in rm.modules(model):
        m.enabled = False
    n_layers = len(rm.modules(model))
    inter_size = int(rm.modules(model)[0].intermediate_size)
    final_layer = n_layers - 1

    val_gold = load_val_items_generic(cfg["val128_gold_items"])
    val_k2 = load_val_items_generic(cfg["val128_k2_targets"]) if Path(cfg["val128_k2_targets"]).is_file() else []
    print(f"[Phase B] Loaded val128 Gold ({len(val_gold)} items) and val128-k2 ({len(val_k2)} items).")

    # --- Preflight & Shared Base val128 Greedy Stream (used by B1 & B4) ---
    base_stream_path = out_dir / "shared_base_val128_stream.json"
    if not base_stream_path.is_file() or force:
        print("[Preflight] Computing untuned base CE baselines + shared base val128 greedy stream...")
        with rm.off(model):
            base_ce_gold = eval_val_ce(model, val_gold)
            base_ce_k2 = eval_val_ce(model, val_k2) if val_k2 else None
            base_greedy = eval_val_greedy(model, val_gold, tokenizer, batch_size=batch_size, cap=cap, return_sequences=True)
        write_json_atomic(base_stream_path, {
            "base_ce_gold": base_ce_gold,
            "base_ce_k2": base_ce_k2,
            "base_greedy_summary": {k: v for k, v in base_greedy.items() if k != "sequences"},
            "sequences": base_greedy["sequences"],
        })
        print(
            f"[Preflight] Untuned base: Gold CE={base_ce_gold['val_ce']:.4f}, "
            f"k2 CE={base_ce_k2['val_ce'] if base_ce_k2 else 'N/A'}, "
            f"val128 acc={100*base_greedy['accuracy']:.2f}% (len={base_greedy['tokens_mean']})"
        )
    shared_stream_bundle = json.loads(base_stream_path.read_text(encoding="utf-8"))
    shared_base_seqs = shared_stream_bundle["sequences"]

    # Helper to load survivors for all existing sparse arms
    sparse_arms_cfg = cfg["sparse_arms"]
    available_sparse = {
        name: info for name, info in sparse_arms_cfg.items()
        if Path(info["ckpt_dir"]).exists()
    }
    print(f"[Preflight] Available sparse arms: {list(available_sparse.keys())}")

    # ------------------------------------------------------------------
    # STAGE B1: Per-Token Δa_j(t), 4-Category Breakdown & Temporal Correlations
    # ------------------------------------------------------------------
    b1_path = out_dir / "b1_activation_shifts.json"
    if "b1" in stages and (force or not _stage_is_complete(b1_path)):
        t0 = time.time()
        print("\n=== STAGE B1: Per-Token Δa_j(t) & Firing Contexts ===")
        b1_out: dict[str, Any] = {"complete": False, "arms": {}, "temporal_correlations": {}}
        flat_mats: dict[str, tuple[list[str], np.ndarray]] = {}

        for arm_name, info in available_sparse.items():
            print(f"  [B1] Loading {arm_name}...")
            survivors = load_sparse_rewire_state(model, info["ckpt_dir"])
            own_items = val_gold if info["target_kind"] == "gold" else val_k2

            print(f"  [B1] {arm_name} ({len(survivors)} survivors) on SHARED base stream ({len(shared_base_seqs)} seqs)...")
            shared_rows, flat_mat = collect_per_token_shifts(
                model, survivors, shared_base_seqs, tokenizer, return_flat_matrix=True
            )
            flat_mats[arm_name] = ([s["label"] for s in survivors], flat_mat)

            print(f"  [B1] {arm_name} on OWN target ({len(own_items)} seqs)...")
            own_rows, _ = collect_per_token_shifts(
                model, survivors, own_items, tokenizer, return_flat_matrix=False
            ) if own_items else ([], None)

            b1_out["arms"][arm_name] = {
                "n_survivors": len(survivors),
                "target_kind": info["target_kind"],
                "on_shared_base_stream": shared_rows,
                "on_own_target": own_rows,
            }

        # Temporal correlation matrices across arms on ANSWER positions of the shared base token stream
        corr_pairs = [
            ("gold_r1_s43", "gold_r1_s42"),
            ("k2_r1_s42", "k2_r1_s43"),
            ("gold_r1_s43", "k2_r1_s42"),
            ("gold_r1_s43", "k2_r1_s43"),
        ]
        for a, b in corr_pairs:
            if a in flat_mats and b in flat_mats:
                la, ma = flat_mats[a]
                lb, mb = flat_mats[b]
                cmat = temporal_corr_matrix(ma, mb)
                b1_out["temporal_correlations"][f"{a}_vs_{b}"] = {
                    "positions": "answer_tokens_only",
                    "rows": la,
                    "cols": lb,
                    "corr": [[round(float(x), 4) for x in row] for row in cmat],
                }

        b1_out["elapsed_sec"] = round(time.time() - t0, 2)
        b1_out["complete"] = True
        write_json_atomic(b1_path, b1_out)
        print(f"[B1] Saved {b1_path} in {b1_out['elapsed_sec']}s")

    # ------------------------------------------------------------------
    # STAGE B2: Sparse Causal Ablations (LOO CE + Greedy Top-LOO & Functional Groups)
    # ------------------------------------------------------------------
    b2_path = out_dir / "b2_sparse_ablations.json"
    if "b2" in stages and (force or not _stage_is_complete(b2_path)):
        t0 = time.time()
        print("\n=== STAGE B2: Sparse Causal Ablations (z_j -> 0) ===")
        b2_out: dict[str, Any] = {"complete": False, "arms": {}}
        if not force and b2_path.is_file():
            try:
                prev = json.loads(b2_path.read_text(encoding="utf-8"))
                if isinstance(prev, dict) and isinstance(prev.get("arms"), dict):
                    b2_out["arms"] = dict(prev["arms"])
                    print(f"  [B2] Resuming from partial file; already completed arms: {list(b2_out['arms'].keys())}")
            except (OSError, ValueError):
                pass

        for arm_name, info in available_sparse.items():
            if arm_name in b2_out["arms"]:
                print(f"  [B2] Skipping already-completed arm {arm_name}")
                continue
            survivors = load_sparse_rewire_state(model, info["ckpt_dir"])
            surv_keys = {(s["layer"], s["idx"]) for s in survivors}
            own_items = val_gold if info["target_kind"] == "gold" else val_k2

            print(f"  [B2] {arm_name}: intact baseline CE & greedy...")
            intact_ce = eval_val_ce(model, own_items) if own_items else None
            intact_greedy = eval_val_greedy(model, val_gold, tokenizer, batch_size=batch_size, cap=cap)

            # Tier 1: Fast CE LOO for EVERY individual survivor
            loo_ce_rows = []
            if own_items and intact_ce is not None:
                for s in survivors:
                    with ablate_sparse_neurons(model, [(s["layer"], s["idx"])]):
                        c = eval_val_ce(model, own_items)
                    loo_ce_rows.append({
                        "layer": s["layer"],
                        "idx": s["idx"],
                        "label": s["label"],
                        "val_ce": c["val_ce"],
                        "delta_ce": round(c["val_ce"] - intact_ce["val_ce"], 6),
                    })
                loo_ce_rows.sort(key=lambda r: -abs(r["delta_ce"]))

            # Tier 2: Greedy val128 evals for curated priority LOO + functional groups
            plan = B2_CURATED_PLAN.get(arm_name, {"priority_loo": [], "groups": {}})
            priority_keys = [k for k in plan["priority_loo"] if k in surv_keys]
            # Also include top-3 CE drivers if not already in priority list
            for r in loo_ce_rows[:3]:
                k = (r["layer"], r["idx"])
                if k not in priority_keys:
                    priority_keys.append(k)

            loo_greedy_rows = []
            for L, j in priority_keys:
                lbl = f"L{L} #{j}"
                print(f"    [B2 greedy LOO] {arm_name} minus {lbl}...")
                with ablate_sparse_neurons(model, [(L, j)]):
                    g = eval_val_greedy(model, val_gold, tokenizer, batch_size=batch_size, cap=cap)
                loo_greedy_rows.append({
                    "layer": L, "idx": j, "label": lbl,
                    "delta_acc_pp": round(100.0 * (g["accuracy"] - intact_greedy["accuracy"]), 2),
                    "delta_len": round(g["tokens_mean"] - intact_greedy["tokens_mean"], 2),
                    **g,
                })

            group_rows = {}
            for gname, gkeys in plan["groups"].items():
                valid = [k for k in gkeys if k in surv_keys]
                if not valid:
                    continue
                print(f"    [B2 greedy GROUP] {arm_name} minus {gname} ({len(valid)} neurons)...")
                with ablate_sparse_neurons(model, valid):
                    g_ce = eval_val_ce(model, own_items) if own_items else None
                    g_gr = eval_val_greedy(model, val_gold, tokenizer, batch_size=batch_size, cap=cap)
                group_rows[gname] = {
                    "neurons": [[L, j] for L, j in valid],
                    "val_ce": g_ce["val_ce"] if g_ce else None,
                    "delta_ce": round(g_ce["val_ce"] - intact_ce["val_ce"], 6) if (g_ce and intact_ce) else None,
                    "delta_acc_pp": round(100.0 * (g_gr["accuracy"] - intact_greedy["accuracy"]), 2),
                    "delta_len": round(g_gr["tokens_mean"] - intact_greedy["tokens_mean"], 2),
                    **g_gr,
                }

            b2_out["arms"][arm_name] = {
                "intact_ce": intact_ce,
                "intact_greedy": intact_greedy,
                "loo_ce_all": loo_ce_rows,
                "loo_greedy": loo_greedy_rows,
                "group_ablations": group_rows,
            }
            write_json_atomic(b2_path, b2_out)  # incremental checkpoint (complete=False until all arms finish)

        b2_out["elapsed_sec"] = round(time.time() - t0, 2)
        b2_out["complete"] = True
        write_json_atomic(b2_path, b2_out)
        print(f"[B2] Saved {b2_path} in {b2_out['elapsed_sec']}s")

    # ------------------------------------------------------------------
    # STAGE B3: Dense Gold Rank Check + Energy-Matched Dense LoRA Knockouts
    # ------------------------------------------------------------------
    b3_path = out_dir / "b3_dense_knockouts.json"
    if "b3" in stages and (force or not _stage_is_complete(b3_path)):
        t0 = time.time()
        print("\n=== STAGE B3: Energy-Matched Base-Clamping Knockouts Inside Dense LoRA ===")
        rlens_mats = None
        if cfg.get("rlens_pt") and Path(cfg["rlens_pt"]).is_file():
            raw_rl = torch.load(str(cfg["rlens_pt"]), map_location="cpu", weights_only=False)
            rlens_mats = {int(k): v.float() for k, v in raw_rl["J"].items()}

        mods = rm.modules(model)
        down_by_layer = {int(m.layer): m.down_proj.weight.detach().float().cpu() for m in mods}

        # Collect union of sparse survivor keys per regime from checkpoints
        union_keys: dict[str, set[tuple[int, int]]] = {"gold": set(), "k2": set()}
        for arm_name, info in available_sparse.items():
            survs = load_sparse_rewire_state(model, info["ckpt_dir"])
            union_keys[info["target_kind"]].update((s["layer"], s["idx"]) for s in survs)

        b3_out: dict[str, Any] = {"complete": False, "arms": {}}
        if not force and b3_path.is_file():
            try:
                prev = json.loads(b3_path.read_text(encoding="utf-8"))
                if isinstance(prev, dict) and isinstance(prev.get("arms"), dict):
                    b3_out["arms"] = dict(prev["arms"])
                    print(f"  [B3] Resuming from partial file; already completed arms: {list(b3_out['arms'].keys())}")
            except (OSError, ValueError):
                pass

        dense_specs = [
            ("dense_k2", "k2", val_k2),
            ("dense_gold", "gold", val_gold),
        ]
        for dname, regime, ce_items in dense_specs:
            if dname in b3_out["arms"]:
                print(f"  [B3] Skipping already-completed arm {dname}")
                continue
            ad_dir = cfg["dense_adapters"].get(dname)
            if not ad_dir or not Path(ad_dir).is_dir():
                print(f"  [B3] Skipping {dname} (adapter dir not found: {ad_dir})")
                continue
            print(f"  [B3] Computing Dense LoRA read-energy ranks & matched controls for {dname}...")
            energy = compute_dense_lora_read_energy(ad_dir, num_layers=n_layers, intermediate=inter_size)
            n_al = min(25, max(1, (n_layers * inter_size - 2 * len(union_keys[regime])) // 4))
            design = build_energy_matched_dense_knockout(
                energy, sorted(union_keys[regime]), down_by_layer, rlens_mats=rlens_mats, final_layer=final_layer, n_aligned=n_al
            )
            print(
                f"    {dname}: sparse in Top-30={design['sparse_in_top30']}, Top-100={design['sparse_in_top100']}, "
                f"median_rank={design['sparse_median_rank']} | "
                f"Aligned-25 cos={design['aligned_mean_sub_cos']} vs Control-25 cos={design['control_mean_sub_cos']}"
            )

            conds = [
                ("intact", None),
                ("knockout_exact_sparse", _to_layer_dict(design["exact_sparse"])),
                ("knockout_exact_sparse_control", _to_layer_dict(design["exact_sparse_control"])),
                ("knockout_sparse_plus_aligned25", _to_layer_dict(design["exact_sparse"] + design["aligned_25"])),
                ("knockout_sparse_plus_control25", _to_layer_dict(design["exact_sparse_control"] + design["control_25"])),
            ]
            cond_results = {}
            intact_ce_val = None
            intact_acc_val = None
            for cname, ko_map in conds:
                n_ko = sum(len(v) for v in ko_map.values()) if ko_map else 0
                print(f"    [B3] Running {dname} :: {cname} (knocking out {n_ko} distinct MLP neuron reads)...")
                with dense_lora_overlay(model, ad_dir, knockout_mlp_reads=ko_map):
                    c_ce = eval_val_ce(model, ce_items) if ce_items else None
                    c_gr = eval_val_greedy(model, val_gold, tokenizer, batch_size=batch_size, cap=cap)
                if cname == "intact":
                    intact_ce_val = c_ce["val_ce"] if c_ce else None
                    intact_acc_val = c_gr["accuracy"]
                cond_results[cname] = {
                    "n_knocked_out": n_ko,
                    "val_ce": c_ce["val_ce"] if c_ce else None,
                    "delta_ce": round(c_ce["val_ce"] - intact_ce_val, 6) if (c_ce and intact_ce_val is not None) else None,
                    "delta_acc_pp": round(100.0 * (c_gr["accuracy"] - intact_acc_val), 2) if intact_acc_val is not None else 0.0,
                    **c_gr,
                }
            b3_out["arms"][dname] = {"design": design, "conditions": cond_results}
            write_json_atomic(b3_path, b3_out)

        b3_out["elapsed_sec"] = round(time.time() - t0, 2)
        b3_out["complete"] = True
        write_json_atomic(b3_path, b3_out)
        print(f"[B3] Saved {b3_path} in {b3_out['elapsed_sec']}s")

    # ------------------------------------------------------------------
    # STAGE B4: Final-Layer Effective Write Rank Across All 4 Dense Arms
    # ------------------------------------------------------------------
    b4_path = out_dir / "b4_dense_effective_rank.json"
    if "b4" in stages and (force or not _stage_is_complete(b4_path)):
        t0 = time.time()
        print("\n=== STAGE B4: Final-Layer Effective Write Rank (Δh_final PCA) Across 4 Dense Arms ===")
        rlens_mats = None
        if cfg.get("rlens_pt") and Path(cfg["rlens_pt"]).is_file():
            raw_rl = torch.load(str(cfg["rlens_pt"]), map_location="cpu", weights_only=False)
            rlens_mats = {int(k): v.float() for k, v in raw_rl["J"].items()}
        mods = rm.modules(model)
        down_by_layer = {int(m.layer): m.down_proj.weight.detach().float().cpu() for m in mods}

        # Build sparse R-Lens orthonormal bases for Gold & k=2 R^2 explained
        sparse_bases: dict[str, torch.Tensor] = {}
        for regime, arm_list in (("gold", ["gold_r1_s42", "gold_r1_s43"]), ("k2", ["k2_r1_s42", "k2_r1_s43"])):
            keys = set()
            for an in arm_list:
                if an in available_sparse:
                    for s in load_sparse_rewire_state(model, available_sparse[an]["ckpt_dir"]):
                        keys.add((s["layer"], s["idx"]))
            if keys:
                vecs = []
                for L, j in sorted(keys):
                    v = down_by_layer[L][:, j].float()
                    if rlens_mats is not None and L != final_layer and L in rlens_mats:
                        v = rlens_mats[L].float() @ v
                    vecs.append(v)
                Q, _, _ = torch.linalg.svd(torch.stack(vecs, dim=0).T, full_matrices=False)
                sparse_bases[regime] = Q

        b4_out: dict[str, Any] = {"complete": False, "arms": {}}
        for dname, ad_dir in cfg["dense_adapters"].items():
            if not ad_dir or not Path(ad_dir).is_dir():
                print(f"  [B4] Skipping {dname} (missing: {ad_dir})")
                continue
            basis = sparse_bases.get("gold") if "gold" in dname else (sparse_bases.get("k2") if "k2" in dname else None)
            print(f"  [B4] Measuring Δh_final effective rank for {dname}...")
            b4_out["arms"][dname] = measure_final_hidden_effective_rank(
                model, ad_dir, shared_base_seqs, sparse_subspace_basis=basis
            )
            r = b4_out["arms"][dname]
            print(
                f"    {dname}: PR={r['participation_ratio']}, d90={r['d90']}, d95={r['d95']}, "
                f"rms_shift={r['rms_delta_h_norm']}, sparse_R2={r.get('sparse_r2_explained', 'N/A')}"
            )
        b4_out["elapsed_sec"] = round(time.time() - t0, 2)
        b4_out["complete"] = True
        write_json_atomic(b4_path, b4_out)
        print(f"[B4] Saved {b4_path} in {b4_out['elapsed_sec']}s")

    # ------------------------------------------------------------------
    # STAGE B5: 5-Minute Peek at Saved Pre-Collapse Offline-GRPO Checkpoints
    # ------------------------------------------------------------------
    b5_path = out_dir / "b5_offgrpo_peek.json"
    if "b5" in stages and (force or not _stage_is_complete(b5_path)):
        t0 = time.time()
        print("\n=== STAGE B5: Pre-Collapse Offline-GRPO Checkpoint Peek ===")
        off_dir = Path(cfg.get("offgrpo_sparse_run_dir", ""))
        b5_out: dict[str, Any] = {"complete": False, "run_dir": str(off_dir), "steps": {}}
        if not off_dir.is_dir():
            print(f"  [B5] Offline-GRPO run dir not found: {off_dir}; skipping.")
        else:
            for step in cfg.get("offgrpo_peek_steps", [32, 64, 128, 256, 512]):
                ckpt = off_dir / "checkpoints" / f"checkpoint-{step}"
                if not (ckpt / "rewire_state.safetensors").is_file():
                    print(f"  [B5] Missing checkpoint-{step}; skipping.")
                    continue
                survs = load_sparse_rewire_state(model, ckpt)
                print(f"  [B5] Evaluating Offline-GRPO step-{step} ({len(survs)} nonzero z_det)...")
                g = eval_val_greedy(model, val_gold, tokenizer, batch_size=batch_size, cap=cap)
                b5_out["steps"][str(step)] = {
                    "step": int(step),
                    "nonzero_z_det": len(survs),
                    **g,
                }
                print(
                    f"    step-{step}: nz={len(survs)}, acc={100*g['accuracy']:.2f}%, "
                    f"len={g['tokens_mean']}, capped={g['capped']}, loops={g['style_counts']['repetition_loop']}"
                )
        b5_out["elapsed_sec"] = round(time.time() - t0, 2)
        b5_out["complete"] = True
        write_json_atomic(b5_path, b5_out)
        print(f"[B5] Saved {b5_path} in {b5_out['elapsed_sec']}s")

    print(f"\n[Phase B] ALL REQUESTED STAGES COMPLETE in {(time.time() - t_global) / 60:.1f} min -> {out_dir}")


def check_paths(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Print and return a fast path-existence report before loading any model weights."""
    report: dict[str, Any] = {}
    for k in ("model_dir", "val128_gold_items", "val128_k2_targets", "rlens_pt", "offgrpo_sparse_run_dir"):
        p = Path(cfg[k]) if cfg.get(k) else None
        report[k] = {"path": str(p), "exists": bool(p and p.exists())}
    report["sparse_arms"] = {
        name: {"path": info["ckpt_dir"], "exists": (Path(info["ckpt_dir"]) / "rewire_state.safetensors").is_file()}
        for name, info in cfg["sparse_arms"].items()
    }
    report["dense_adapters"] = {
        name: {"path": p, "exists": (Path(p) / "adapter_model.safetensors").is_file()}
        for name, p in cfg["dense_adapters"].items()
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase B Run 1: Unified Causal & Mechanistic Evaluation Suite")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON overriding DEFAULT_PATHS")
    parser.add_argument("--out-dir", type=str, default="/tmp/phase-b-out", help="Output directory for resumable stage JSONs")
    parser.add_argument("--stages", type=str, default="all", help="Comma-separated subset of b1,b2,b3,b4,b5 or 'all'")
    parser.add_argument("--batch-size", type=int, default=32, help="Greedy decoding batch size on A100 (default: 32)")
    parser.add_argument("--force", action="store_true", help="Re-run stages even if output JSON already exists")
    parser.add_argument("--check-paths", action="store_true", help="Verify all configured paths and exit without loading model")
    args = parser.parse_args(argv)

    cfg = json.loads(json.dumps(DEFAULT_PATHS))
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v

    if args.check_paths:
        print(json.dumps(check_paths(cfg), indent=2))
        return 0

    if args.stages.strip().lower() == "all":
        stages = {"b1", "b2", "b3", "b4", "b5"}
    else:
        stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
        invalid = stages - {"b1", "b2", "b3", "b4", "b5"}
        if invalid:
            raise ValueError(f"unknown stages: {invalid}")

    run_suite(cfg, Path(args.out_dir), stages, batch_size=args.batch_size, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
