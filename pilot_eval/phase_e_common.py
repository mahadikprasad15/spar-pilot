"""Shared Phase E primitives for Llama-3.1-8B-Instruct full-GSM8K Sparse Rewiring.

Strictly follows ``.scratch/phase-e-llama8b-full-gsm8k/SPEC.md`` without modifying any sealed
Phase A-C modules (``rewire_module.py``, ``sft.py``, ``sparse_rewiring_plan.py``).

Key components:
  1. Pinned model/dataset/lens constants & deterministic 7,000/473 split + leakage check.
  2. Llama-3.1 single-BOS / single-<|eot_id|> completion-only tokenizer + k=2 first-correct filter.
  3. ``FastRewireMLP`` (frozen BF16 trunk + FP32 trainable reads/masks) + microbatch
     ``SharedMaskCache`` + frozen binary masks + algebraically exact Rank-1 PEFT LoRA export.
  4. Dynamic right-padded batching + exact step-token NLL loss + deterministic multi-epoch order.
  5. Headroom-scaled lambda + s42 band calibration + Track 2 k=2 Go/No-Go gate (McNemar exact).
  6. Content-addressed ``identity_sha256`` resume & safe ``shutil.copyfile`` mirroring.
  7. Neuronpedia J/R-Lens loader (layers 0..30 + L31 identity), orientation sanity check,
     O(S,R) / C(R<-S) energy coverage, and write-space SVD.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pilot_eval import phase_d_common as pdc

# ==============================================================================
# 1. Pinned Phase E Constants (SPEC.md §1)
# ==============================================================================

LLAMA31_8B_REPO = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA31_8B_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
LLAMA31_8B_LAYERS = 32
LLAMA31_8B_HIDDEN = 4096
LLAMA31_8B_INTERMEDIATE = 14336
LLAMA31_8B_FINAL_LAYER = 31

GSM8K_REPO = "openai/gsm8k"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_TRAIN_PARQUET = "main/train-00000-of-00001.parquet"
GSM8K_TEST_PARQUET = "main/test-00000-of-00001.parquet"

MATH500_REPO = "HuggingFaceH4/MATH-500"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH500_FILE = "test.jsonl"

NEURONPEDIA_LENS_REPO = "neuronpedia/jacobian-lens"
LLAMA31_JLENS_FILE = "llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt"
LLAMA31_RLENS_FILE = "llama3.1-8b-it/rlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_rlens.pt"

HF_BACKUP_REPO = "Prasadmahadik/spar-sparse-rewiring-artifacts"
HF_BACKUP_PREFIX = "phase-e"

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
GSM8K_USER_TEMPLATE = "Solve this math problem step by step.\n\n{question}"
MATH500_USER_TEMPLATE = (
    "Solve this math problem step by step and put your final answer inside \\boxed{{}}.\n\n{problem}"
)
EXPECTED_PROMPT_TEMPLATE_SHA256 = "66f595512096d413f9dca7a049e1e43fd7e39cd0bf7252159df43f0f6a2d5c31"

LLAMA3_BOS_ID = 128000
LLAMA3_EOT_ID = 128009
LLAMA3_END_OF_TEXT_ID = 128001
LLAMA3_STOP_IDS: tuple[int, ...] = (128001, 128009)
LLAMA3_SPECIAL_IDS: frozenset[int] = frozenset({128000, 128001, 128009})

# Hard-Concrete constants (exact parity with Phases A-D)
HC_BETA = 2.0 / 3.0
HC_GAMMA = -0.1
HC_ZETA = 1.1
LOG_ALPHA_INIT = 1.0
FREEZE_LOG_ALPHA_ON = 20.0
FREEZE_LOG_ALPHA_OFF = -20.0
U_EPS = 1e-6

# Reference headroom for lambda scaling (Qwen2.5 Gold ΔCE_dense = 0.1777 at λ = 6e-4)
REF_GOLD_DELTA_CE = 0.1777
REF_GOLD_LAMBDA = 6.0e-4

FAST_REWIRE_PARTS: tuple[str, ...] = ("gate", "up")
FAST_REWIRE_TAG = "rewire_"

# ==============================================================================
# 1b. Centralized Regime Registry (extensible to opsd / opd with zero script edits)
# ==============================================================================

PHASE_E_REGIME_SPECS: dict[str, dict[str, Any]] = {
    "gold": {
        "data_subdir": "data",
        "gate_file": None,
        "eval_modes": ("gold_sparse", "gold"),
    },
    "k2": {
        "data_subdir": "data",
        "gate_file": "track2_gate.json",
        "eval_modes": ("k2_gate", "k2_sparse", "k2_full"),
    },
    "hard_rft": {
        "data_subdir": "hard_rft/data",
        "gate_file": "hard_rft_gate.json",
        "eval_modes": ("hard_rft_gate", "hard_rft_sparse", "hard_rft_full"),
    },
    "opsd": {
        "data_subdir": "opsd/data",
        "gate_file": "opsd_gate.json",
        "eval_modes": ("opsd_gate", "opsd_sparse", "opsd_full"),
    },
    "opd": {
        "data_subdir": "opd/data",
        "gate_file": "opd_gate.json",
        "eval_modes": ("opd_gate", "opd_sparse", "opd_full"),
    },
}

PHASE_E_TRAIN_REGIMES: tuple[str, ...] = tuple(PHASE_E_REGIME_SPECS.keys())
PHASE_E_ANALYZE_REGIMES: tuple[str, ...] = ("scout",) + PHASE_E_TRAIN_REGIMES
PHASE_E_VLLM_EVAL_MODES: tuple[str, ...] = ("scout", "parity_gate") + tuple(
    m for spec in PHASE_E_REGIME_SPECS.values() for m in spec["eval_modes"]
)


def get_regime_spec(regime: str) -> dict[str, Any]:
    """Return registry metadata for ``regime``, raising ``ValueError`` if unknown."""
    key = str(regime)
    if key not in PHASE_E_REGIME_SPECS:
        raise ValueError(
            f"Unknown Phase E regime {regime!r}; expected one of {PHASE_E_TRAIN_REGIMES}"
        )
    return dict(PHASE_E_REGIME_SPECS[key])


def regime_data_subdir(regime: str) -> str:
    """Return relative data subdir under ``work_root`` / ``mirror_root`` for ``regime``."""
    return str(get_regime_spec(regime)["data_subdir"])


def parse_vllm_eval_mode(mode: str) -> dict[str, Any]:
    """Parse any Phase E vLLM eval ``--mode`` string into structured metadata."""
    key = str(mode)
    if key == "scout":
        return {
            "mode": key,
            "regime": "scout",
            "gate_only": False,
            "sparse_only": False,
            "scout_mode": True,
            "is_parity_gate": False,
            "requires_gate_check": False,
            "gate_file": None,
        }
    if key == "parity_gate":
        return {
            "mode": key,
            "regime": "gold",
            "gate_only": False,
            "sparse_only": False,
            "scout_mode": False,
            "is_parity_gate": True,
            "requires_gate_check": False,
            "gate_file": None,
        }
    for reg, spec in PHASE_E_REGIME_SPECS.items():
        if key not in spec["eval_modes"]:
            continue
        gate_file = spec["gate_file"]
        gate_only = key == f"{reg}_gate"
        sparse_only = key == f"{reg}_sparse"
        return {
            "mode": key,
            "regime": reg,
            "gate_only": gate_only,
            "sparse_only": sparse_only,
            "scout_mode": False,
            "is_parity_gate": False,
            "requires_gate_check": bool(gate_file is not None and not gate_only),
            "gate_file": gate_file,
        }
    raise ValueError(
        f"Unknown Phase E vLLM eval mode {mode!r}; expected one of {PHASE_E_VLLM_EVAL_MODES}"
    )


# ==============================================================================
# 2. Deterministic Train/Val Split & Leakage Guard (SPEC.md §1.1)
# ==============================================================================

def build_gsm8k_train_val_split(
    n_total: int = 7473,
    *,
    n_train: int = 7000,
    seed: int = 2026,
) -> tuple[list[int], list[int]]:
    """Deterministically partition ``range(n_total)`` into sorted disjoint train/val indices."""
    if not (0 < n_train < n_total):
        raise ValueError(f"Invalid split: n_train={n_train}, n_total={n_total}")
    indices = list(range(int(n_total)))
    random.Random(int(seed)).shuffle(indices)
    train_idx = sorted(indices[:n_train])
    val_idx = sorted(indices[n_train:])
    assert len(train_idx) == n_train and len(val_idx) == n_total - n_train
    assert set(train_idx).isdisjoint(val_idx)
    return train_idx, val_idx


def normalize_question_text(q: str) -> str:
    return re.sub(r"\s+", " ", str(q).strip().lower())


def assert_no_question_overlap(
    train_val_questions: Sequence[str],
    test_questions: Sequence[str],
) -> None:
    """Fail loudly if any normalized question appears in both train/val and test."""
    tv_set = {normalize_question_text(q) for q in train_val_questions}
    overlap = [q for q in test_questions if normalize_question_text(q) in tv_set]
    if overlap:
        raise AssertionError(
            f"Found {len(overlap)} overlapping questions between train/val and test; sample={overlap[0]!r}"
        )


# ==============================================================================
# 3. Llama-3.1 Prompt Rendering, Tokenization & k=2 First-Correct Filter
# ==============================================================================

def render_llama3_prompt(
    tokenizer: Any,
    user_content: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


def encode_llama3_prompt_ids(
    tokenizer: Any,
    prompt_str: str,
    *,
    bos_id: int = LLAMA3_BOS_ID,
) -> list[int]:
    """Encode an already-rendered Llama-3 chat prompt with ``add_special_tokens=False`` and
    assert single BOS (forbids vLLM double-BOS drift; P1-1).
    """
    ids = [int(x) for x in tokenizer.encode(prompt_str, add_special_tokens=False)]
    if len(ids) < 2:
        raise AssertionError(f"Prompt token sequence too short: {ids!r}")
    if ids[0] != bos_id:
        raise AssertionError(f"Expected BOS={bos_id} at index 0, got {ids[0]}")
    if ids[1] == bos_id:
        raise AssertionError(f"Double-BOS detected in encoded prompt: {ids[:4]}")
    return ids


def build_vllm_prompt_inputs(
    tokenizer: Any,
    prompt_strs: Sequence[str],
    *,
    bos_id: int = LLAMA3_BOS_ID,
) -> list[dict[str, list[int]]]:
    """Build vLLM ``TokensPrompt`` dicts (``{'prompt_token_ids': [...]}``) so vLLM never
    re-adds a second BOS token onto chat-rendered prompts (P1-1).
    """
    return [{"prompt_token_ids": encode_llama3_prompt_ids(tokenizer, p, bos_id=bos_id)} for p in prompt_strs]


def assert_vllm_output_single_bos(
    outputs: Sequence[Any],
    *,
    bos_id: int = LLAMA3_BOS_ID,
) -> None:
    """Assert every returned vLLM RequestOutput received exactly one leading BOS token (P1-1)."""
    for idx, out in enumerate(outputs):
        pids = getattr(out, "prompt_token_ids", None)
        if not pids or len(pids) < 2:
            raise AssertionError(f"vLLM output {idx}: missing or short prompt_token_ids={pids!r}")
        if int(pids[0]) != bos_id:
            raise AssertionError(f"vLLM output {idx}: expected leading BOS={bos_id}, got {pids[:4]}")
        if int(pids[1]) == bos_id:
            raise AssertionError(f"vLLM output {idx}: DOUBLE BOS detected in vLLM input: {pids[:4]}")


def prompt_template_sha256(tokenizer: Any, *, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    sample = render_llama3_prompt(
        tokenizer, GSM8K_USER_TEMPLATE.format(question="What is 2 + 2?"), system_prompt=system_prompt
    )
    return hashlib.sha256(sample.encode("utf-8")).hexdigest()


def verify_prompt_template_sha256(
    tokenizer: Any,
    *,
    expected_sha256: str = EXPECTED_PROMPT_TEMPLATE_SHA256,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    actual = prompt_template_sha256(tokenizer, system_prompt=system_prompt)
    if actual != expected_sha256:
        raise AssertionError(
            f"Prompt template SHA-256 mismatch vs Step 0 anchor: actual={actual}, expected={expected_sha256}"
        )
    return actual


def tokenize_llama3_sft_item(
    tokenizer: Any,
    *,
    question: str,
    target: str,
    item_id: str,
    source_index: int,
    gold: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_seq_len: int = 2048,
    bos_id: int = LLAMA3_BOS_ID,
    eot_id: int = LLAMA3_EOT_ID,
) -> dict[str, Any]:
    """Tokenize one Llama-3.1 SFT example with strict single-BOS, single-<|eot_id|>,
    exact prompt/completion boundary, and completion-only labels (SPEC.md §1.2).
    """
    user_content = GSM8K_USER_TEMPLATE.format(question=question)
    prompt_str = render_llama3_prompt(tokenizer, user_content, system_prompt=system_prompt)
    full_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": target},
    ]
    full_str = str(tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False))

    prefix = [int(x) for x in tokenizer.encode(prompt_str, add_special_tokens=False)]
    tokens = [int(x) for x in tokenizer.encode(full_str, add_special_tokens=False)]

    if len(tokens) < 2:
        raise AssertionError(f"{item_id}: tokenized sequence too short ({len(tokens)})")
    if tokens[0] != bos_id:
        raise AssertionError(f"{item_id}: expected BOS={bos_id} at index 0, got {tokens[0]}")
    if tokens[1] == bos_id:
        raise AssertionError(f"{item_id}: double-BOS detected (tokens[:2]={tokens[:2]})")
    if tokens[: len(prefix)] != prefix:
        raise AssertionError(f"{item_id}: prompt/completion token boundary mismatch")

    completion_tokens = tokens[len(prefix) :]
    eot_positions = [i for i, tid in enumerate(completion_tokens) if tid == eot_id]
    if len(eot_positions) != 1:
        raise AssertionError(
            f"{item_id}: expected exactly 1 <|eot_id|> ({eot_id}) in completion, found {len(eot_positions)}"
        )
    # Trim any trailing template whitespace after the single supervised <|eot_id|>
    end_pos = len(prefix) + eot_positions[0] + 1
    tokens = tokens[:end_pos]
    if tokens[-1] != eot_id:
        raise AssertionError(f"{item_id}: last token must be <|eot_id|> ({eot_id}), got {tokens[-1]}")
    if len(tokens) > max_seq_len:
        raise AssertionError(f"{item_id}: sequence length {len(tokens)} exceeds max_seq_len={max_seq_len}")

    labels = [-100] * len(prefix) + tokens[len(prefix) :]
    return {
        "id": str(item_id),
        "source_index": int(source_index),
        "question": str(question),
        "gold": str(gold),
        "target": str(target),
        "prompt": prompt_str,
        "prompt_tokens": len(prefix),
        "completion_tokens": len(tokens) - len(prefix),
        "input_ids": tokens,
        "labels": labels,
    }


def select_k2_first_correct(
    candidates: Sequence[Mapping[str, Any]],
    *,
    gold: str,
) -> dict[str, Any] | None:
    """First-correct deterministic filter for Sampling-SFT k=2 (zero length cherry-picking)."""
    gold_frac = pdc.parse_gold_fraction(gold)
    for idx, cand in enumerate(candidates):
        capped = bool(cand.get("capped", False))
        text = str(cand.get("text", ""))
        if capped or not text.strip():
            continue
        tm = pdc.extract_true_math_last_number(text, capped=False)
        if tm["status"] == "valid" and tm["extracted"] == gold_frac:
            return {
                "selected_index": int(idx),
                "text": text,
                "tokens": int(cand.get("tokens", len(text.split()))),
                "tm_rule": tm["rule"],
            }
    return None


def _gold_in_final_paragraph(text: str, gold_frac: Any) -> bool:
    """Check if ``gold_frac`` appears anywhere in the final non-empty paragraph (P1-2 phrasing audit)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    region = paras[-1] if paras else text
    for m in pdc._NUM_RE.findall(region):
        val = pdc._to_frac(m)
        if val is not None and val == gold_frac:
            return True
    return False


def select_hard_rft_frontier(
    candidates: Sequence[Mapping[str, Any]],
    *,
    gold: str,
    min_correct: int = 1,
    max_correct: int = 7,
) -> dict[str, Any]:
    """Difficulty-aware frontier filter (DART-Math / DAPO style) on G rollouts:
      - Scores ALL G candidates with gold-blind True-Math (capped -> wrong).
      - Records per-candidate extracted value, rule, correctness, and ``gold_in_final_para``
        (directly measuring P1-2 phrasing-vs-difficulty false negatives).
      - Drops 0/G (unsolved) and G/G (already mastered easy prompts, n_correct > max_correct).
      - Keeps ONLY 1..max_correct mixed-frontier prompts, selecting the FIRST correct uncapped
        completion (zero length cherry-picking; equal weight 1 per frontier prompt).
    """
    g = len(candidates)
    if g == 0:
        raise ValueError("select_hard_rft_frontier requires at least one candidate")
    gold_frac = pdc.parse_gold_fraction(gold)
    correct_indices: list[int] = []
    correct_lens: list[int] = []
    wrong_lens: list[int] = []
    scored_candidates: list[dict[str, Any]] = []
    first_correct_rule: str | None = None

    for idx, cand in enumerate(candidates):
        capped = bool(cand.get("capped", False))
        text = str(cand.get("text", ""))
        tok_len = int(cand.get("tokens", len(text.split())))
        ok = False
        rule = "capped" if capped else "empty"
        extracted_str: str | None = None
        if not capped and text.strip():
            tm = pdc.extract_true_math_last_number(text, capped=False)
            rule = str(tm["rule"])
            extracted_str = str(tm["extracted"]) if tm["extracted"] is not None else None
            ok = (tm["status"] == "valid" and tm["extracted"] == gold_frac)
        gold_in_para = False if ok else (False if capped else _gold_in_final_paragraph(text, gold_frac))
        scored_candidates.append({
            "idx": int(idx),
            "tokens": tok_len,
            "capped": capped,
            "extracted": extracted_str,
            "tm_rule": rule,
            "correct": bool(ok),
            "gold_in_final_para": bool(gold_in_para),
            "text": text,
        })
        if ok:
            correct_indices.append(int(idx))
            correct_lens.append(tok_len)
            if first_correct_rule is None:
                first_correct_rule = rule
        else:
            wrong_lens.append(tok_len)

    n_ok = len(correct_indices)
    if n_ok < int(min_correct):
        return {
            "keep": False,
            "reason": "all_wrong" if n_ok == 0 else "below_min_correct",
            "n_correct": n_ok,
            "G": g,
            "correct_lens": correct_lens,
            "wrong_lens": wrong_lens,
            "scored_candidates": scored_candidates,
            "selected": None,
        }
    if n_ok > int(max_correct):
        return {
            "keep": False,
            "reason": "saturated_easy",
            "n_correct": n_ok,
            "G": g,
            "correct_lens": correct_lens,
            "wrong_lens": wrong_lens,
            "scored_candidates": scored_candidates,
            "selected": None,
        }

    sel_idx = correct_indices[0]
    sel_cand = candidates[sel_idx]
    bucket = "hard_1_3" if n_ok <= 3 else ("med_4_5" if n_ok <= 5 else "near_6_7")
    return {
        "keep": True,
        "reason": "frontier_kept",
        "n_correct": n_ok,
        "G": g,
        "difficulty_bucket": bucket,
        "correct_lens": correct_lens,
        "wrong_lens": wrong_lens,
        "scored_candidates": scored_candidates,
        "selected": {
            "selected_index": int(sel_idx),
            "text": str(sel_cand.get("text", "")),
            "tokens": int(sel_cand.get("tokens", len(str(sel_cand.get("text", "")).split()))),
            "tm_rule": first_correct_rule,
        },
    }


# ==============================================================================
# 4. FastRewireMLP (BF16 Frozen Trunk + FP32 Trainables) & Exact LoRA Export
# ==============================================================================

def _hc_deterministic_gate(log_alpha):
    import torch

    return torch.clamp(torch.sigmoid(log_alpha.float()) * (HC_ZETA - HC_GAMMA) + HC_GAMMA, 0.0, 1.0)


def _hc_default_gate(layer: int, log_alpha):
    del layer
    return _hc_deterministic_gate(log_alpha)


def hc_expected_active(log_alpha):
    import torch

    offset = HC_BETA * math.log(-HC_GAMMA / HC_ZETA)
    return torch.sigmoid(log_alpha.float() - offset).sum()


def hc_sample_gate_from_u(log_alpha, u):
    import torch

    u_safe = u.float().clamp(U_EPS, 1.0 - U_EPS)
    logit_u = torch.log(u_safe) - torch.log1p(-u_safe)
    s = torch.sigmoid((logit_u + log_alpha.float()) / HC_BETA)
    return torch.clamp(s * (HC_ZETA - HC_GAMMA) + HC_GAMMA, 0.0, 1.0)


class MicrobatchSharedMaskCache:
    """Caches one uniform noise draw ``u`` per layer for the active microbatch so gradient
    checkpointing recomputation sees identical ``u`` while gradients still flow into ``log_alpha``.
    """

    def __init__(self, *, seed: int = 1042, device: Any = "cpu"):
        import torch

        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self._cache: dict[int, Any] = {}

    def clear(self) -> None:
        self._cache.clear()

    def gate(self, layer: int, log_alpha):
        import torch

        u = self._cache.get(int(layer))
        if u is None or u.shape != log_alpha.shape or u.device != log_alpha.device:
            if self.generator.device != log_alpha.device:
                state_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.generator, device=self.generator.device).item())
                self.generator = torch.Generator(device=log_alpha.device)
                self.generator.manual_seed(state_seed)
            u = torch.empty(log_alpha.shape, device=log_alpha.device, dtype=torch.float32).uniform_(
                U_EPS, 1.0 - U_EPS, generator=self.generator
            )
            self._cache[int(layer)] = u
        return hc_sample_gate_from_u(log_alpha, u)


def is_fast_rewire_parameter(name: str) -> bool:
    return FAST_REWIRE_TAG in name


def _decoder_layers(model):
    for path in (("model", "layers"), ("base_model", "model", "model", "layers")):
        node = model
        try:
            for attr in path:
                node = getattr(node, attr)
        except AttributeError:
            continue
        return node
    raise ValueError("Cannot locate decoder layers on model")


class FastRewireMLP:  # dynamically subclassed via torch.nn.Module at runtime
    pass


def _build_fast_rewire_mlp_class():
    import torch
    from torch import nn

    class _FastRewireMLP(nn.Module):
        """Drop-in replacement for LlamaMLP keeping base projections frozen in BF16 (or FP32)
        while holding ``rewire_A_*``, ``rewire_B_*``, and ``rewire_log_alpha`` strictly in FP32.
        """

        def __init__(self, mlp, layer: int, *, rank: int = 1, seed: int = 42, mask_init: float = LOG_ALPHA_INIT, gate=None):
            super().__init__()
            if not isinstance(rank, int) or rank < 1:
                raise ValueError(f"FastRewireMLP requires rank >= 1, got {rank!r}")
            for attr in ("gate_proj", "up_proj", "down_proj", "act_fn"):
                if not hasattr(mlp, attr):
                    raise ValueError(f"MLP missing {attr}")
            self.gate_proj = mlp.gate_proj
            self.up_proj = mlp.up_proj
            self.down_proj = mlp.down_proj
            self.act_fn = mlp.act_fn
            for proj in (self.gate_proj, self.up_proj, self.down_proj):
                if getattr(proj, "bias", None) is not None:
                    raise ValueError("Expected bias-free Llama MLP projections")

            w = self.gate_proj.weight
            neurons, hidden = w.shape
            if tuple(self.up_proj.weight.shape) != (neurons, hidden) or tuple(self.down_proj.weight.shape) != (hidden, neurons):
                raise ValueError("Inconsistent gate/up/down MLP projection shapes")

            self.layer = int(layer)
            self.rank = int(rank)
            self.seed = int(seed)
            self.hidden_size = int(hidden)
            self.intermediate_size = int(neurons)
            self.enabled = True
            self.gate = gate if gate is not None else _hc_default_gate

            device = w.device
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.layer)
            for part in FAST_REWIRE_PARTS:  # fixed draw order: gate, then up
                dirs = torch.randn(self.rank, hidden, generator=gen, dtype=torch.float32) / math.sqrt(hidden)
                self.register_parameter(
                    f"rewire_A_{part}", nn.Parameter(dirs.to(device=device, dtype=torch.float32))
                )
                self.register_parameter(
                    f"rewire_B_{part}",
                    nn.Parameter(torch.zeros(neurons, self.rank, device=device, dtype=torch.float32)),
                )
            self.rewire_log_alpha = nn.Parameter(
                torch.full((neurons,), float(mask_init), device=device, dtype=torch.float32)
            )

        def gate_values(self):
            return self.gate(self.layer, self.rewire_log_alpha)

        def pre_activations(self, x):
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if self.enabled:
                x_f32 = x.float()
                z = self.gate_values().float()
                d_gate = z * ((x_f32 @ self.rewire_A_gate.T) @ self.rewire_B_gate.T)
                d_up = z * ((x_f32 @ self.rewire_A_up.T) @ self.rewire_B_up.T)
                gate = gate + d_gate.to(gate.dtype)
                up = up + d_up.to(up.dtype)
            return gate, up

        def forward(self, x):
            gate, up = self.pre_activations(x)
            return self.down_proj(self.act_fn(gate) * up)

        def extra_repr(self) -> str:
            return f"layer={self.layer}, rank={self.rank}, hidden={self.hidden_size}, neurons={self.intermediate_size}"

    return _FastRewireMLP


_FAST_REWIRE_CLS = None


def get_fast_rewire_cls():
    global _FAST_REWIRE_CLS
    if _FAST_REWIRE_CLS is None:
        _FAST_REWIRE_CLS = _build_fast_rewire_mlp_class()
    return _FAST_REWIRE_CLS


def install_fast_rewire(model, *, rank: int = 1, seed: int = 42, mask_init: float = LOG_ALPHA_INIT, gate=None):
    """Wrap every decoder layer's MLP with ``FastRewireMLP`` and freeze all base parameters."""
    cls = get_fast_rewire_cls()
    layers = _decoder_layers(model)
    if any(isinstance(layer.mlp, cls) for layer in layers):
        raise ValueError("Model already has FastRewireMLP installed")
    for _, p in model.named_parameters():
        p.requires_grad_(False)
    mods = []
    for idx, layer in enumerate(layers):
        layer.mlp = cls(layer.mlp, idx, rank=rank, seed=seed, mask_init=mask_init, gate=gate)
        mods.append(layer.mlp)
    return mods


def fast_rewire_modules(model) -> list[Any]:
    cls = get_fast_rewire_cls()
    found = [layer.mlp for layer in _decoder_layers(model) if isinstance(layer.mlp, cls)]
    if not found:
        raise ValueError("Model has no FastRewireMLP modules installed")
    return found


def set_fast_rewire_gate(model, gate) -> None:
    for m in fast_rewire_modules(model):
        m.gate = gate if gate is not None else _hc_default_gate


def fast_rewire_trainable_parameters(model) -> list[tuple[str, Any]]:
    return sorted((n, p) for n, p in model.named_parameters() if is_fast_rewire_parameter(n))


@contextlib.contextmanager
def fast_rewire_off(model):
    mods = fast_rewire_modules(model)
    prev = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m, st in zip(mods, prev):
            m.enabled = st


@contextlib.contextmanager
def fast_rewire_ablate_neurons(
    model,
    ablate_neurons: Sequence[tuple[int, int]],
    *,
    strict_active: bool = True,
):
    """Temporarily zero the deterministic hard-concrete gate for targeted ``(layer, idx)`` neurons.

    Restores original ``rewire_log_alpha`` values unconditionally on exit.
    """
    import torch

    mod_by_layer = {int(m.layer): m for m in fast_rewire_modules(model)}
    by_layer: dict[int, list[int]] = {}
    for layer_id, n_idx in ablate_neurons:
        L = int(layer_id)
        idx = int(n_idx)
        if L not in mod_by_layer:
            raise ValueError(f"Unknown FastRewireMLP layer {L}; available={sorted(mod_by_layer.keys())}")
        mod = mod_by_layer[L]
        if not (0 <= idx < int(mod.intermediate_size)):
            raise ValueError(
                f"Neuron index {idx} out of range for layer {L} (intermediate_size={mod.intermediate_size})"
            )
        by_layer.setdefault(L, []).append(idx)

    saved: dict[int, Any] = {}
    try:
        with torch.no_grad():
            for L, idxs in by_layer.items():
                mod = mod_by_layer[L]
                uniq = sorted(set(idxs))
                if strict_active:
                    z_det = _hc_deterministic_gate(mod.rewire_log_alpha)
                    inactive = [i for i in uniq if float(z_det[i].item()) <= 0.0]
                    if inactive:
                        raise ValueError(
                            f"strict_active=True: requested ablation of inactive neuron(s) in layer {L}: {inactive}"
                        )
                saved[L] = mod.rewire_log_alpha.detach().clone()
                idx_t = torch.tensor(uniq, dtype=torch.long, device=mod.rewire_log_alpha.device)
                mod.rewire_log_alpha[idx_t] = FREEZE_LOG_ALPHA_OFF
        yield model
    finally:
        with torch.no_grad():
            for L, prev_la in saved.items():
                mod_by_layer[L].rewire_log_alpha.copy_(prev_la)


def freeze_fast_rewire_masks(model) -> dict[str, Any]:
    """Harden ``rewire_log_alpha`` in place (z_det > 0 -> +20, else -20), disable mask grad,
    and register row-zeroing hooks on inactive rows of ``rewire_B_{gate,up}`` during polish.
    """
    import torch

    set_fast_rewire_gate(model, None)
    active_by_layer: dict[int, list[int]] = {}
    for mod in fast_rewire_modules(model):
        with torch.no_grad():
            z = _hc_deterministic_gate(mod.rewire_log_alpha)
            surv = z > 0.0
            idxs = torch.nonzero(surv, as_tuple=False).flatten().tolist()
            active_by_layer[int(mod.layer)] = [int(i) for i in idxs]
    set_fast_rewire_frozen_binary_mask(model, active_by_layer)
    return {
        "nz_total": sum(len(v) for v in active_by_layer.values()),
        "active_by_layer": active_by_layer,
    }


def set_fast_rewire_frozen_binary_mask(model, active_by_layer: Mapping[int, Sequence[int]]) -> None:
    """Lock ``rewire_log_alpha`` to binary +20 / -20 strictly on ``active_by_layer`` and mask
    inactive ``rewire_B_*`` gradients to exact zero.
    """
    import torch

    set_fast_rewire_gate(model, None)
    for mod in fast_rewire_modules(model):
        idxs = sorted({int(i) for i in active_by_layer.get(int(mod.layer), ())})
        with torch.no_grad():
            la = torch.full_like(mod.rewire_log_alpha, FREEZE_LOG_ALPHA_OFF, dtype=torch.float32)
            mask_vec = torch.zeros_like(la)
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=la.device)
                la[idx_t] = FREEZE_LOG_ALPHA_ON
                mask_vec[idx_t] = 1.0
            mod.rewire_log_alpha.copy_(la)
        mod.rewire_log_alpha.requires_grad_(False)
        mod.rewire_log_alpha.grad = None

        mask_col = mask_vec.unsqueeze(-1)
        for part in FAST_REWIRE_PARTS:
            b = getattr(mod, f"rewire_B_{part}")
            a = getattr(mod, f"rewire_A_{part}")
            b.requires_grad_(len(idxs) > 0)
            a.requires_grad_(len(idxs) > 0)
            if getattr(b, "_phase_e_hook_handle", None) is not None:
                b._phase_e_hook_handle.remove()
            if len(idxs) > 0:
                b._phase_e_hook_handle = b.register_hook(
                    lambda g, mc=mask_col: g * mc.to(device=g.device, dtype=g.dtype)
                )
            else:
                b._phase_e_hook_handle = None
                b.grad = None
                a.grad = None


def reset_fast_rewire_reads(model, *, seed: int = 42) -> None:
    """Re-initialize ``rewire_A_*`` (``N(0, 1)/sqrt(hidden)``, gate then up) and zero ``rewire_B_*``."""
    import torch

    for mod in fast_rewire_modules(model):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(mod.layer))
        with torch.no_grad():
            for part in FAST_REWIRE_PARTS:
                dirs = torch.randn(mod.rank, mod.hidden_size, generator=gen, dtype=torch.float32) / math.sqrt(mod.hidden_size)
                a = getattr(mod, f"rewire_A_{part}")
                b = getattr(mod, f"rewire_B_{part}")
                a.copy_(dirs.to(device=a.device, dtype=torch.float32))
                b.zero_()
                a.grad = None
                b.grad = None


def save_fast_rewire_state(model, path: str | Path) -> Path:
    from safetensors.torch import save_file

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tensors = {n: p_t.detach().cpu().float().contiguous() for n, p_t in fast_rewire_trainable_parameters(model)}
    save_file(tensors, str(p))
    return p


def load_fast_rewire_state(model, path: str | Path) -> None:
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(path))
    param_map = dict(fast_rewire_trainable_parameters(model))
    missing = set(param_map.keys()) - set(sd.keys())
    if missing:
        raise ValueError(f"Missing rewire tensors in {path}: {sorted(missing)[:5]}")
    with torch.no_grad():
        for name, param in param_map.items():
            param.copy_(sd[name].to(device=param.device, dtype=param.dtype))


def extract_fast_rewire_survivors(model) -> list[dict[str, Any]]:
    """Extract sorted zero-based survivor records ``(layer, idx, log_alpha, z_det, v_norm, gate_norm, up_norm)``."""
    import torch

    rows: list[dict[str, Any]] = []
    for mod in fast_rewire_modules(model):
        with torch.no_grad():
            la = mod.rewire_log_alpha.detach().float().cpu()
            z = _hc_deterministic_gate(la)
            idxs = torch.nonzero(z > 0.0, as_tuple=False).flatten().tolist()
            if not idxs:
                continue
            w_down = mod.down_proj.weight.detach().float().cpu()  # [hidden, neurons]
            a_g = mod.rewire_A_gate.detach().float().cpu()
            b_g = mod.rewire_B_gate.detach().float().cpu()
            a_u = mod.rewire_A_up.detach().float().cpu()
            b_u = mod.rewire_B_up.detach().float().cpu()
            norm_ag = float(a_g.norm().item())
            norm_au = float(a_u.norm().item())
            for i in idxs:
                idx = int(i)
                rows.append({
                    "layer": int(mod.layer),
                    "idx": idx,
                    "log_alpha": round(float(la[idx].item()), 6),
                    "z_det": round(float(z[idx].item()), 6),
                    "v_norm": round(float(w_down[:, idx].norm().item()), 6),
                    "gate_read_norm": round(float(b_g[idx].norm().item()) * norm_ag, 6),
                    "up_read_norm": round(float(b_u[idx].norm().item()) * norm_au, 6),
                })
    rows.sort(key=lambda r: (r["layer"], r["idx"]))
    return rows


def export_rewire_to_peft_lora(
    model,
    out_dir: str | Path,
    *,
    base_model_name: str = LLAMA31_8B_REPO,
) -> dict[str, Any]:
    """Export a frozen binary ``FastRewireMLP`` checkpoint as an algebraically identical
    Rank-1 PEFT LoRA adapter on ``["gate_proj", "up_proj"]`` (SPEC.md §3.2).
    """
    import torch
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mods = fast_rewire_modules(model)
    rank = int(mods[0].rank)
    tensors: dict[str, Any] = {}
    nz_total = 0
    active_by_layer: dict[str, list[int]] = {}

    with torch.no_grad():
        for mod in mods:
            if int(mod.rank) != rank:
                raise ValueError("Mixed ranks across layers not supported for LoRA export")
            z = _hc_deterministic_gate(mod.rewire_log_alpha.detach().float().cpu())
            # Enforce binary hardening before export (0.0 or 1.0 within 1e-6)
            non_binary = ((z > 1e-6) & (z < 1.0 - 1e-6)).any().item()
            if non_binary:
                raise AssertionError(
                    f"Layer {mod.layer}: export_rewire_to_peft_lora requires hardened binary masks (z in {{0,1}})"
                )
            z_bin = (z > 0.5).float()
            idxs = torch.nonzero(z_bin > 0.5, as_tuple=False).flatten().tolist()
            nz_total += len(idxs)
            if idxs:
                active_by_layer[str(mod.layer)] = [int(i) for i in idxs]

            for part in FAST_REWIRE_PARTS:
                a = getattr(mod, f"rewire_A_{part}").detach().float().cpu().contiguous()
                b = getattr(mod, f"rewire_B_{part}").detach().float().cpu().contiguous()
                b_masked = (z_bin.unsqueeze(1) * b).contiguous()
                prefix = f"base_model.model.model.layers.{mod.layer}.mlp.{part}_proj"
                tensors[f"{prefix}.lora_A.weight"] = a
                tensors[f"{prefix}.lora_B.weight"] = b_masked

    weights_path = out / "adapter_model.safetensors"
    save_file(tensors, str(weights_path))
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": str(base_model_name),
        "r": rank,
        "lora_alpha": rank,  # scaling = lora_alpha / r == 1.0 identically
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["gate_proj", "up_proj"],
        "inference_mode": True,
    }
    pdc.write_json_atomic(out / "adapter_config.json", adapter_cfg)
    nnz_b = sum(int(torch.count_nonzero(v).item()) for k, v in tensors.items() if ".lora_B." in k)
    if nnz_b > 2 * nz_total * rank:
        raise AssertionError(f"Exported LoRA B sparsity violated: nnz_b={nnz_b} > {2 * nz_total * rank}")
    return {
        "out_dir": str(out),
        "weights_path": str(weights_path),
        "weights_sha256": file_sha256(weights_path),
        "nz_total": int(nz_total),
        "nnz_lora_b": int(nnz_b),
        "active_by_layer": active_by_layer,
    }


# ==============================================================================
# 5. Dynamic Right-Padded Batching, Loss & Schedules
# ==============================================================================

def collate_right_padded(
    items: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int = LLAMA3_END_OF_TEXT_ID,
    pad_to_multiple_of: int = 8,
) -> dict[str, Any]:
    """Right-pad variable-length ``input_ids`` / ``labels`` with explicit ``attention_mask``."""
    import torch

    if not items:
        raise ValueError("Empty batch")
    max_len = max(len(it["input_ids"]) for it in items)
    if pad_to_multiple_of > 1:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    bs = len(items)
    input_ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    for row_i, it in enumerate(items):
        ids = it["input_ids"]
        lbl = it["labels"]
        n = len(ids)
        input_ids[row_i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[row_i, :n] = torch.tensor(lbl, dtype=torch.long)
        attention_mask[row_i, :n] = 1
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def compute_batch_nll_sum(model, input_ids, labels, *, attention_mask=None):
    """Compute exact summed completion-only FP32 NLL and count of supervised target tokens."""
    import torch.nn.functional as F

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    n_tok = int(valid.sum().item())
    if n_tok == 0:
        return shift_logits.sum() * 0.0, 0
    nll_sum = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return nll_sum, n_tok


def eval_completion_ce(
    model,
    items: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 8,
    pad_token_id: int = LLAMA3_END_OF_TEXT_ID,
) -> dict[str, Any]:
    """Evaluate exact completion-only mean CE (in FP32 logits) across ``items``."""
    import torch

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tok = 0
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            batch = collate_right_padded(chunk, pad_token_id=pad_token_id, pad_to_multiple_of=8)
            ids = batch["input_ids"].to(device)
            lbl = batch["labels"].to(device)
            mask = batch["attention_mask"].to(device)
            nll_sum, n_tok = compute_batch_nll_sum(model, ids, lbl, attention_mask=mask)
            total_nll += float(nll_sum.item())
            total_tok += int(n_tok)
    if was_training:
        model.train()
    if total_tok == 0:
        raise ValueError("Zero supervised tokens in eval_completion_ce")
    return {"ce": total_nll / total_tok, "total_nll": total_nll, "total_tokens": total_tok, "n_items": len(items)}


def build_multi_epoch_order(n_items: int, *, total_examples_needed: int, seed: int = 42) -> list[int]:
    """Deterministic multi-epoch shuffled item order shared across Sparse L0, Arm B, and Arm C."""
    if n_items <= 0 or total_examples_needed <= 0:
        raise ValueError(f"Invalid order args: n_items={n_items}, total_examples_needed={total_examples_needed}")
    order: list[int] = []
    epoch = 0
    while len(order) < total_examples_needed:
        idxs = list(range(n_items))
        random.Random(int(seed) + 1009 * epoch).shuffle(idxs)
        order.extend(idxs)
        epoch += 1
    return order[:total_examples_needed]


def lr_multiplier(step: int, *, warmup: int, total: int, min_ratio: float = 0.0) -> float:
    """1-based step LR multiplier: linear warmup to 1.0, then cosine decay to ``min_ratio``."""
    if not 1 <= step <= total:
        raise ValueError(f"step {step} outside 1..{total}")
    if warmup > 0 and step <= warmup:
        return step / float(warmup)
    if total <= warmup:
        return 1.0
    prog = (step - warmup) / float(total - warmup)
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_ratio + (1.0 - min_ratio) * cos_val)


# ==============================================================================
# 6. Lambda Calibration & Track 2 Go/No-Go Gate (SPEC.md §4.3, §4.5)
# ==============================================================================

def headroom_scaled_lambda(
    delta_ce_dense: float,
    *,
    ref_delta_ce: float = REF_GOLD_DELTA_CE,
    ref_lambda: float = REF_GOLD_LAMBDA,
) -> float:
    if delta_ce_dense <= 0.0:
        raise ValueError(f"delta_ce_dense must be positive, got {delta_ce_dense}")
    return float(ref_lambda * (delta_ce_dense / ref_delta_ce))


def decide_lambda_calibration(
    current_lambda: float,
    *,
    nz: int,
    val_ce_recovery: float,
    min_nz: int = 6,
    max_nz: int = 50,
    min_recovery: float = 0.75,
) -> dict[str, Any]:
    """Pre-specified single-step s42 calibration rule (SPEC.md §4.3; zero test-1319 peeking).

    Unambiguous priority order (resolves P2-5):
      1. ``nz > max_nz`` AND ``val_ce_recovery < min_recovery`` -> ``diagnostic_stop``
         (too many active neurons AND poor recovery indicates an optimization/LR problem;
         halving λ would push nz even higher).
      2. ``nz > max_nz`` -> ``double`` (2.0 × λ).
      3. ``nz < min_nz`` OR ``val_ce_recovery < min_recovery`` -> ``halve`` (0.5 × λ).
      4. Otherwise (``min_nz <= nz <= max_nz`` and ``val_ce_recovery >= min_recovery``) -> ``accept``.
    """
    if nz > max_nz and val_ce_recovery < min_recovery:
        return {
            "action": "diagnostic_stop",
            "reason": f"contradictory regime: nz={nz}>{max_nz} AND val_ce_recovery={val_ce_recovery:.4f}<{min_recovery}",
            "prev_lambda": float(current_lambda),
            "next_lambda": None,
        }
    if nz > max_nz:
        return {
            "action": "double",
            "reason": f"nz={nz}>{max_nz}",
            "prev_lambda": float(current_lambda),
            "next_lambda": float(2.0 * current_lambda),
        }
    if nz < min_nz or val_ce_recovery < min_recovery:
        return {
            "action": "halve",
            "reason": f"nz={nz}<{min_nz} or val_ce_recovery={val_ce_recovery:.4f}<{min_recovery}",
            "prev_lambda": float(current_lambda),
            "next_lambda": float(0.5 * current_lambda),
        }
    return {
        "action": "accept",
        "reason": f"nz={nz} in [{min_nz},{max_nz}] and val_ce_recovery={val_ce_recovery:.4f}>={min_recovery}",
        "prev_lambda": float(current_lambda),
        "next_lambda": float(current_lambda),
    }


def assert_track2_gate_allows_full(
    work_root: str | Path,
    mirror_root: str | Path | None = None,
    *,
    override_gate: bool = False,
) -> dict[str, Any]:
    """Enforce Track 2 k=2 Go/No-Go gate before running sparse/controls/full eval (P2-2)."""
    candidates = [Path(work_root) / "k2" / "track2_gate.json"]
    if mirror_root is not None:
        candidates.append(Path(mirror_root) / "k2" / "track2_gate.json")
    gate_path = next((p for p in candidates if p.is_file()), None)
    if gate_path is None:
        if override_gate:
            return {"decision": "OVERRIDE_NO_FILE"}
        raise RuntimeError(
            f"Track 2 k2_full refused: missing track2_gate.json (checked {[str(c) for c in candidates]}). "
            "Run k2_gate / scout first."
        )
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    decision = str(gate.get("decision", ""))
    if decision == "AUTO_GO":
        return gate
    if override_gate and decision == "BORDERLINE_PAUSE":
        return gate
    raise RuntimeError(
        f"Track 2 k2_full refused by gate ({gate_path}): decision={decision!r} "
        f"(Δ={gate.get('delta_tm_pp')} pp, p_mcnemar_gt={gate.get('p_mcnemar_greater')}). "
        "Pass --override-k2-gate only to override BORDERLINE_PAUSE."
    )


def _extract_final_sentence_region(text: str) -> str:
    """Return the final sentence of the final non-empty line (blank-line invariant)."""
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return ""
    last_line = lines[-1]
    segs = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last_line) if s.strip()]
    return segs[-1] if segs else last_line


def count_blank_lines(text: str) -> int:
    """Count blank-line breaks (``\\n\\s*\\n+``) inside ``text``."""
    return len(re.findall(r"\n[ \t]*\n+", str(text)))


def gold_in_final_sentence(text: str, gold: str) -> bool:
    """Check whether the gold numeric value appears in the final sentence (blank-line invariant)."""
    gold_frac = pdc.parse_gold_fraction(gold)
    region = _extract_final_sentence_region(str(text))
    if not region:
        return False
    for m in pdc._NUM_RE.findall(region):
        val = pdc._to_frac(m)
        if val is not None and val == gold_frac:
            return True
    return False


def gold_in_final_paragraph(text: str, gold: str) -> bool:
    """Legacy check whether the gold numeric value appears anywhere in the final paragraph."""
    gold_frac = pdc.parse_gold_fraction(gold)
    return _gold_in_final_paragraph(str(text), gold_frac)


def compute_gsm8k_phrasing_audit(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit GSM8K responses for True-Math accuracy vs blank-line-invariant final-sentence placement.

    Reports blank-line formatting telemetry and legacy ``gold_in_final_para`` metrics alongside the
    primary ``gold_in_final_sentence`` phrasing metric so newline ablations cannot masquerade as
    answer-placement changes.
    """
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "tm_correct": 0,
            "tm_acc": 0.0,
            "gold_in_final_sentence_correct": 0,
            "gold_in_final_sentence_acc": 0.0,
            "wrong_with_gold_in_final_sentence_count": 0,
            "wrong_with_gold_in_final_sentence_pct": 0.0,
            "phrasing_gap_pp": 0.0,
            "blank_lines_mean": 0.0,
            "frac_with_blank_line": 0.0,
            "legacy_gold_in_final_para_acc": 0.0,
            "legacy_wrong_with_gold_in_final_para_count": 0,
            "per_item_gold_in_final_sentence": {},
        }

    tm_ok_count = 0
    sent_ok_count = 0
    wrong_sent_count = 0
    legacy_para_ok_count = 0
    legacy_wrong_para_count = 0
    blank_counts: list[int] = []
    per_item_sent: dict[str, bool] = {}

    for idx, rec in enumerate(records):
        gold = str(rec.get("gold", ""))
        text = str(rec.get("text", "") or "")
        capped = bool(rec.get("capped", False))
        if "true_math_correct" in rec and rec["true_math_correct"] is not None:
            tm_ok = bool(rec["true_math_correct"])
        else:
            if capped or not text.strip():
                tm_ok = False
            else:
                gold_frac = pdc.parse_gold_fraction(gold)
                tm = pdc.extract_true_math_last_number(text, capped=False)
                tm_ok = bool(tm["status"] == "valid" and tm["extracted"] == gold_frac)

        has_gold_in_sent = False if (capped or not text.strip()) else gold_in_final_sentence(text, gold)
        sent_ok = bool(tm_ok or has_gold_in_sent)

        has_gold_in_para = False if (capped or not text.strip()) else gold_in_final_paragraph(text, gold)
        para_ok = bool(tm_ok or has_gold_in_para)

        n_blanks = count_blank_lines(text)
        blank_counts.append(n_blanks)

        tm_ok_count += int(tm_ok)
        sent_ok_count += int(sent_ok)
        if not tm_ok and has_gold_in_sent:
            wrong_sent_count += 1
        legacy_para_ok_count += int(para_ok)
        if not tm_ok and has_gold_in_para:
            legacy_wrong_para_count += 1

        item_id = rec.get("id")
        per_item_sent[str(item_id) if item_id is not None else str(idx)] = bool(sent_ok)

    tm_acc = tm_ok_count / float(n)
    sent_acc = sent_ok_count / float(n)
    legacy_para_acc = legacy_para_ok_count / float(n)
    return {
        "n": int(n),
        "tm_correct": int(tm_ok_count),
        "tm_acc": round(tm_acc, 6),
        "gold_in_final_sentence_correct": int(sent_ok_count),
        "gold_in_final_sentence_acc": round(sent_acc, 6),
        "wrong_with_gold_in_final_sentence_count": int(wrong_sent_count),
        "wrong_with_gold_in_final_sentence_pct": round(100.0 * (wrong_sent_count / float(n)), 4),
        "phrasing_gap_pp": round(100.0 * (sent_acc - tm_acc), 4),
        "blank_lines_mean": round(float(np.mean(blank_counts)), 4),
        "frac_with_blank_line": round(float(np.mean([1.0 if b > 0 else 0.0 for b in blank_counts])), 4),
        "legacy_gold_in_final_para_acc": round(legacy_para_acc, 6),
        "legacy_wrong_with_gold_in_final_para_count": int(legacy_wrong_para_count),
        "per_item_gold_in_final_sentence": per_item_sent,
    }


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Exact Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        val = (float(p_values[idx]) * m) / float(rank)
        running_min = min(running_min, val)
        q_sorted[rank_rev] = max(0.0, min(1.0, running_min))
    out = [0.0] * m
    for rank_rev, idx in enumerate(order):
        out[idx] = round(q_sorted[rank_rev], 6)
    return out


def export_ablated_peft_lora(
    source_lora_dir: str | Path,
    out_dir: str | Path,
    ablate_neurons: Sequence[tuple[int, int]],
    *,
    strict_active: bool = True,
) -> dict[str, Any]:
    """Export an exact Rank-1 PEFT LoRA with targeted ``(layer, neuron_idx)`` rows in ``lora_B``
    zeroed for both ``gate_proj`` and ``up_proj`` without modifying ``lora_A`` or any other row.
    """
    import torch
    from safetensors.torch import load_file, save_file

    src = Path(source_lora_dir)
    out = Path(out_dir)
    weights_src = src / "adapter_model.safetensors"
    cfg_src = src / "adapter_config.json"
    if not weights_src.is_file() or not cfg_src.is_file():
        raise FileNotFoundError(f"Source LoRA adapter incomplete under {src}")

    src_sha = file_sha256(weights_src)
    adapter_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    raw_tensors = load_file(str(weights_src))
    tensors = {k: v.detach().float().clone().contiguous() for k, v in raw_tensors.items()}

    nnz_before = sum(int(torch.count_nonzero(v).item()) for k, v in tensors.items() if ".lora_B." in k)
    targets = sorted({(int(L), int(idx)) for L, idx in ablate_neurons})

    rows_zeroed_gate = 0
    rows_zeroed_up = 0
    already_zero_targets: list[list[int]] = []

    for L, idx in targets:
        k_gate = f"base_model.model.model.layers.{L}.mlp.gate_proj.lora_B.weight"
        k_up = f"base_model.model.model.layers.{L}.mlp.up_proj.lora_B.weight"
        if k_gate not in tensors:
            raise KeyError(f"Missing {k_gate} in {weights_src}")
        if k_up not in tensors:
            raise KeyError(f"Missing {k_up} in {weights_src}")

        g_b = tensors[k_gate]
        u_b = tensors[k_up]
        if idx < 0 or idx >= g_b.shape[0] or idx >= u_b.shape[0]:
            raise IndexError(
                f"Neuron index out of bounds for L{L} #{idx} (gate rows={g_b.shape[0]}, up rows={u_b.shape[0]})"
            )

        g_nonzero = bool(torch.count_nonzero(g_b[idx]).item() > 0)
        u_nonzero = bool(torch.count_nonzero(u_b[idx]).item() > 0)
        if not g_nonzero and not u_nonzero:
            already_zero_targets.append([L, idx])
            if strict_active:
                raise ValueError(
                    f"Refusing to ablate inactive neuron L{L} #{idx} (both gate_proj and up_proj lora_B rows are already zero)"
                )

        if g_nonzero:
            rows_zeroed_gate += 1
        if u_nonzero:
            rows_zeroed_up += 1
        g_b[idx, :] = 0.0
        u_b[idx, :] = 0.0

    # Verify every targeted row is exact zero
    for L, idx in targets:
        for part in ("gate_proj", "up_proj"):
            key = f"base_model.model.model.layers.{L}.mlp.{part}.lora_B.weight"
            if int(torch.count_nonzero(tensors[key][idx]).item()) != 0:
                raise AssertionError(f"Ablated row {key}[{idx}] is not exact zero")

    nnz_after = sum(int(torch.count_nonzero(v).item()) for k, v in tensors.items() if ".lora_B." in k)
    if nnz_after > nnz_before:
        raise AssertionError(f"nnz_after ({nnz_after}) exceeded nnz_before ({nnz_before})")

    out.mkdir(parents=True, exist_ok=True)
    weights_out = out / "adapter_model.safetensors"
    save_file(tensors, str(weights_out))
    pdc.write_json_atomic(out / "adapter_config.json", adapter_cfg)
    manifest = {
        "source_lora_dir": str(src),
        "source_lora_sha256": src_sha,
        "ablated_lora_sha256": file_sha256(weights_out),
        "ablated_neurons": [[L, idx] for L, idx in targets],
        "n_ablated_neurons": len(targets),
        "nnz_before": int(nnz_before),
        "nnz_after": int(nnz_after),
        "rows_zeroed_gate": int(rows_zeroed_gate),
        "rows_zeroed_up": int(rows_zeroed_up),
        "already_zero_targets": already_zero_targets,
    }
    pdc.write_json_atomic(out / "ablation_manifest.json", manifest)
    return manifest


def exact_mcnemar_two_sided(b_fixes: int, c_regs: int) -> float:
    """Exact two-sided binomial McNemar p-value."""
    total = int(b_fixes) + int(c_regs)
    if total == 0:
        return 1.0
    p_one = exact_mcnemar_greater(max(int(b_fixes), int(c_regs)), min(int(b_fixes), int(c_regs)))
    return float(min(1.0, 2.0 * p_one))


def exact_mcnemar_greater(b_fixes: int, c_regs: int) -> float:
    """Exact one-sided binomial McNemar p-value P(Bin(b+c, 0.5) >= b)."""
    n = int(b_fixes) + int(c_regs)
    if n == 0:
        return 1.0
    b = int(b_fixes)
    # Sum C(n, k) * 0.5^n for k = b..n in log-space / exact comb
    denom = float(2 ** n) if n <= 1000 else None
    if denom is not None:
        return float(sum(math.comb(n, k) for k in range(b, n + 1)) / denom)
    # Normal approx with continuity correction for huge discordant counts (>1000)
    z = (b - 0.5 * n - 0.5) / math.sqrt(0.25 * n)
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def evaluate_track2_gate(
    base_correct: Sequence[int | bool],
    dense_correct: Sequence[int | bool],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Pre-specified Go/No-Go gate vs Untuned Base (SPEC.md §4.5; tightened per P1-3):
      - ``AUTO_GO``: strictly requires ``delta_tm_pp > 0`` AND one-sided McNemar ``p < alpha (0.05)``.
      - ``BORDERLINE_PAUSE``: ``delta_tm_pp > 0`` with ``p >= alpha`` (even if ``>= +1.0 pp``; pause & look).
      - ``NO_GO``: ``delta_tm_pp <= 0``.
    """
    if len(base_correct) != len(dense_correct) or len(base_correct) == 0:
        raise ValueError("base_correct and dense_correct must be non-empty and equal length")
    n = len(base_correct)
    b_arr = [int(bool(x)) for x in base_correct]
    d_arr = [int(bool(x)) for x in dense_correct]
    acc_base = sum(b_arr) / n
    acc_dense = sum(d_arr) / n
    delta_pp = 100.0 * (acc_dense - acc_base)
    fixes = sum(1 for bv, dv in zip(b_arr, d_arr) if bv == 0 and dv == 1)
    regs = sum(1 for bv, dv in zip(b_arr, d_arr) if bv == 1 and dv == 0)
    p_greater = exact_mcnemar_greater(fixes, regs)

    if delta_pp <= 0.0:
        decision = "NO_GO"
        exit_code = 0
    elif p_greater < alpha:
        decision = "AUTO_GO"
        exit_code = 0
    else:
        decision = "BORDERLINE_PAUSE"
        exit_code = 10

    return {
        "n": n,
        "base_acc": round(acc_base, 6),
        "dense_acc": round(acc_dense, 6),
        "delta_tm_pp": round(delta_pp, 4),
        "fixes": int(fixes),
        "regressions": int(regs),
        "net_flips": int(fixes - regs),
        "p_mcnemar_greater": round(p_greater, 6),
        "decision": decision,
        "recommended_exit_code": int(exit_code),
    }


def assert_regime_gate_allows_full(
    regime: str,
    work_root: str | Path,
    mirror_root: str | Path | None = None,
    *,
    override_gate: bool = False,
) -> dict[str, Any]:
    """Enforce Go/No-Go gate for gated regimes (from ``PHASE_E_REGIME_SPECS``) before full runs."""
    spec = PHASE_E_REGIME_SPECS.get(str(regime))
    fname = spec.get("gate_file") if spec is not None else None
    if fname is None:
        return {"decision": "UNCONDITIONAL"}
    candidates = [Path(work_root) / str(regime) / str(fname)]
    if mirror_root is not None:
        candidates.append(Path(mirror_root) / str(regime) / str(fname))
    gate_path = next((p for p in candidates if p.is_file()), None)
    if gate_path is None:
        if override_gate:
            return {"decision": "OVERRIDE_NO_FILE"}
        raise RuntimeError(
            f"{regime} full run refused: missing {fname} (checked {[str(c) for c in candidates]})."
        )
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    decision = str(gate.get("decision", ""))
    if decision == "AUTO_GO":
        return gate
    if override_gate and decision == "BORDERLINE_PAUSE":
        return gate
    raise RuntimeError(
        f"{regime} full run refused by gate ({gate_path}): decision={decision!r} "
        f"(Δ={gate.get('delta_tm_pp')} pp, p_mcnemar_gt={gate.get('p_mcnemar_greater')}). "
        "Pass --override-k2-gate only to override BORDERLINE_PAUSE."
    )


# ==============================================================================
# 7. Content-Addressed Resume, File Hashing & Safe /workspace Mirroring
# ==============================================================================

def compute_identity_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_safetensors_sha256(directory: str | Path) -> str:
    d = Path(directory)
    files = sorted(p for p in d.glob("*.safetensors") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {d}")
    return compute_identity_sha256({p.name: file_sha256(p) for p in files})


def invalidate_unit_completion(unit_dir: str | Path) -> None:
    """Unlink stale ``complete.json`` BEFORE writing new outputs (Phase D P1-1 guardrail)."""
    cpath = Path(unit_dir) / "complete.json"
    if cpath.exists():
        cpath.unlink()


def mark_unit_complete(
    unit_dir: str | Path,
    *,
    identity_sha256: str,
    payload: Mapping[str, Any] | None = None,
) -> Path:
    """Seal completion with SHA-256 of EVERY file currently in ``unit_dir`` (P1-5)."""
    u = Path(unit_dir)
    u.mkdir(parents=True, exist_ok=True)
    sealed_files: dict[str, str] = {}
    for p in sorted(u.rglob("*")):
        if p.is_file() and p.name != "complete.json" and not p.name.endswith(".tmp"):
            rel = p.relative_to(u).as_posix()
            sealed_files[rel] = file_sha256(p)
    rec: dict[str, Any] = {
        "complete": True,
        "identity_sha256": str(identity_sha256),
        "sealed_files_sha256": sealed_files,
    }
    if payload:
        rec.update(dict(payload))
    cpath = u / "complete.json"
    pdc.write_json_atomic(cpath, rec)
    return cpath


def is_unit_complete(
    unit_dir: str | Path,
    *,
    expected_identity_sha256: str,
    required_n: int | None = None,
) -> bool:
    u = Path(unit_dir)
    cpath = u / "complete.json"
    if not cpath.exists():
        return False
    try:
        data = json.loads(cpath.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict) or not data.get("complete"):
        return False
    if data.get("identity_sha256") != expected_identity_sha256:
        return False
    if data.get("aborted") or data.get("drift_abort"):
        return False
    if required_n is not None and int(data.get("n", -1)) != int(required_n):
        return False
    # Verify EVERY sealed file exists and matches its recorded SHA-256 (P1-5)
    sealed = data.get("sealed_files_sha256")
    if not isinstance(sealed, dict):
        return False
    for rel, expected_h in sealed.items():
        fp = u / rel
        if not fp.is_file():
            return False
        if file_sha256(fp) != expected_h:
            return False
    return True


def mirror_file_bytes(src: str | Path, dst: str | Path) -> Path:
    """Byte-only copy (``shutil.copyfile``) safe for RunPod sl-0 FUSE volumes that refuse ``utime``."""
    s, d = Path(src), Path(dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(str(s), str(d))
    return d


def mirror_dir_bytes(src_dir: str | Path, dst_dir: str | Path) -> int:
    """Copy a directory safely to a FUSE volume: unlink destination ``complete.json`` FIRST,
    copy all payload files, and copy ``complete.json`` strictly LAST (P1-5).
    """
    s_root, d_root = Path(src_dir), Path(dst_dir)
    d_complete = d_root / "complete.json"
    if d_complete.exists():
        d_complete.unlink()

    all_files = sorted(p for p in s_root.rglob("*") if p.is_file() and not p.name.endswith(".tmp"))
    non_markers = [p for p in all_files if p.name != "complete.json"]
    markers = [p for p in all_files if p.name == "complete.json"]

    copied = 0
    for p in non_markers:
        rel = p.relative_to(s_root)
        mirror_file_bytes(p, d_root / rel)
        copied += 1
    for p in markers:
        rel = p.relative_to(s_root)
        mirror_file_bytes(p, d_root / rel)
        copied += 1
    return copied


def restore_from_mirror_if_needed(
    local_dir: str | Path,
    mirror_dir: str | Path | None,
    *,
    expected_identity_sha256: str,
    required_n: int | None = None,
) -> bool:
    """If local NVMe dir was wiped (new Pod) but persistent ``mirror_dir`` holds a verified
    complete unit matching ``expected_identity_sha256``, restore it onto local NVMe automatically.
    """
    if is_unit_complete(local_dir, expected_identity_sha256=expected_identity_sha256, required_n=required_n):
        return True
    if mirror_dir is not None and is_unit_complete(
        mirror_dir, expected_identity_sha256=expected_identity_sha256, required_n=required_n
    ):
        n = mirror_dir_bytes(mirror_dir, local_dir)
        print(f"[restore] Restored {n} verified files from {mirror_dir} -> {local_dir}", flush=True)
        return True
    return False


def upload_file_to_hf(
    local_file: str | Path,
    *,
    path_in_repo: str,
    repo_id: str = HF_BACKUP_REPO,
) -> bool:
    token = resolve_hf_token()
    if not token:
        return False
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_file(
        repo_id=repo_id,
        repo_type="dataset",
        path_or_fileobj=str(local_file),
        path_in_repo=str(path_in_repo),
    )
    print(f"[HF] Uploaded {local_file} -> hf://{repo_id}/{path_in_repo}", flush=True)
    return True


def resolve_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        return get_token() or None
    except Exception:
        return None


def upload_folder_to_hf(
    local_dir: str | Path,
    *,
    path_in_repo: str,
    repo_id: str = HF_BACKUP_REPO,
) -> bool:
    token = resolve_hf_token()
    if not token:
        print(f"[HF] No HF token found; skipping upload of {local_dir}", flush=True)
        return False
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=str(path_in_repo),
    )
    print(f"[HF] Uploaded {local_dir} -> hf://{repo_id}/{path_in_repo}", flush=True)
    return True


# ==============================================================================
# 8. Neuronpedia J/R-Lens Loader, Orientation Check, O(S,R), C(R<-S) & SVD
# ==============================================================================

def load_neuronpedia_lens_pt(path: str | Path) -> dict[int, Any]:
    """Load a Neuronpedia J-Lens or R-Lens ``.pt`` file into ``{layer_idx: Tensor[d, d]}``."""
    import torch

    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    j_dict = obj["J"] if isinstance(obj, dict) and "J" in obj else obj
    out: dict[int, Any] = {}
    for k, v in j_dict.items():
        layer_idx = int(str(k).split(".")[-1])
        if not torch.isfinite(v.float()).all():
            raise ValueError(f"Non-finite values in lens {path} layer {layer_idx}")
        out[layer_idx] = v
    return out


def verify_lens_orientation_against_true_j(
    j_mat: Any,
    true_j_mat: Any,
    *,
    min_cos: float = 0.5,
    n_probes: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare ``J @ v`` vs ``J.T @ v`` against a true Jacobian (or finite-difference linear map)
    on random unit vectors ``v``; strictly detects transposed lenses and enforces SPEC §4.6 ``cos > 0.5`` (P2-1).
    """
    mat = pdc._to_numpy_f64(j_mat)
    ref = pdc._to_numpy_f64(true_j_mat)
    d = mat.shape[0]
    if mat.shape != (d, d) or ref.shape != (d, d):
        raise ValueError(f"Expected matching square matrices, got {mat.shape} vs {ref.shape}")
    rng = np.random.default_rng(int(seed))
    vs = rng.normal(size=(int(n_probes), d))
    vs /= np.maximum(np.linalg.norm(vs, axis=1, keepdims=True), 1e-12)

    def _mean_cos(a_mat: np.ndarray) -> float:
        pred = vs @ a_mat.T  # [k, d] = (A @ v)^T
        targ = vs @ ref.T
        num = np.sum(pred * targ, axis=1)
        den = np.maximum(np.linalg.norm(pred, axis=1) * np.linalg.norm(targ, axis=1), 1e-12)
        return float(np.mean(num / den))

    cos_normal = _mean_cos(mat)
    cos_transposed = _mean_cos(mat.T)
    # Require cos_normal > min_cos AND strictly better than transposed (by > 1e-4 if asymmetric)
    asym = float(np.linalg.norm(ref - ref.T, ord="fro") / max(float(np.linalg.norm(ref, ord="fro")), 1e-12))
    strictly_better = (cos_normal > cos_transposed + 1e-4) if asym > 1e-3 else (cos_normal >= cos_transposed - 1e-6)
    return {
        "shape": [d, d],
        "cos_normal": round(cos_normal, 6),
        "cos_transposed": round(cos_transposed, 6),
        "min_cos_required": float(min_cos),
        "ref_asymmetry": round(asym, 6),
        "passed": bool(cos_normal > min_cos and strictly_better),
    }


def verify_lens_orientation_with_model(
    j_by_layer: Mapping[int, Any],
    model: Any,
    *,
    check_layer: int = 30,
    min_cos: float = 0.5,
    n_probes: int = 8,
    eps: float = 1e-2,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify ``J[check_layer] @ v`` vs ``J[check_layer].T @ v`` directly against the true
    FP32 finite-difference directional derivative of the next decoder block (P1-4 fix: copies
    only that single layer + rotary_emb to FP32 on CPU so BF16 models never hit dtype mismatch
    or BF16 rounding collapse).
    """
    import copy
    import torch

    if check_layer not in j_by_layer:
        raise KeyError(f"Layer {check_layer} missing from lens")
    mat = pdc._to_numpy_f64(j_by_layer[check_layer])
    d = mat.shape[0]
    layers = _decoder_layers(model)
    # Copy ONLY the single target layer to FP32 on CPU (~1% of model memory, exact FP32 FD)
    next_layer_f32 = copy.deepcopy(layers[check_layer + 1]).to(device="cpu", dtype=torch.float32)
    next_layer_f32.eval()

    rng = np.random.default_rng(int(seed))
    h0_np = rng.normal(scale=0.5, size=(1, 4, d))
    vs = rng.normal(size=(int(n_probes), d))
    vs /= np.maximum(np.linalg.norm(vs, axis=1, keepdims=True), 1e-12)

    h0 = torch.tensor(h0_np, device="cpu", dtype=torch.float32)
    pos_ids = torch.arange(4, device="cpu").unsqueeze(0)
    rotary = getattr(getattr(model, "model", None), "rotary_emb", None)
    pos_emb = None
    if rotary is not None:
        rotary_f32 = copy.deepcopy(rotary).to(device="cpu", dtype=torch.float32)
        pe = rotary_f32(h0, pos_ids)
        pos_emb = tuple(t.float() for t in pe) if isinstance(pe, tuple) else pe.float()

    def _run_layer(h_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if pos_emb is not None:
                out = next_layer_f32(h_t, position_embeddings=pos_emb)
            else:
                out = next_layer_f32(h_t)
            return out[0] if isinstance(out, tuple) else out

    cos_norm_list: list[float] = []
    cos_t_list: list[float] = []
    for k in range(int(n_probes)):
        v = vs[k]
        delta = torch.zeros_like(h0)
        delta[0, -1, :] = torch.tensor(eps * v, device="cpu", dtype=torch.float32)
        y_plus = _run_layer(h0 + delta)[0, -1, :].double().numpy()
        y_minus = _run_layer(h0 - delta)[0, -1, :].double().numpy()
        d_true = (y_plus - y_minus) / (2.0 * eps)
        p_norm = mat @ v
        p_t = mat.T @ v
        c_n = float(np.dot(p_norm, d_true) / max(np.linalg.norm(p_norm) * np.linalg.norm(d_true), 1e-12))
        c_t = float(np.dot(p_t, d_true) / max(np.linalg.norm(p_t) * np.linalg.norm(d_true), 1e-12))
        cos_norm_list.append(c_n)
        cos_t_list.append(c_t)

    cos_normal = float(np.mean(cos_norm_list))
    cos_transposed = float(np.mean(cos_t_list))
    return {
        "check_layer": int(check_layer),
        "shape": [d, d],
        "cos_normal": round(cos_normal, 6),
        "cos_transposed": round(cos_transposed, 6),
        "min_cos_required": float(min_cos),
        "passed": bool(cos_normal > min_cos and cos_normal > cos_transposed),
    }


def _gather_transported_vectors(
    items: Sequence[Mapping[str, Any]],
    down_proj_by_layer: Mapping[int, Any],
    j_by_layer: Mapping[int, Any] | None = None,
    *,
    final_layer: int = LLAMA31_8B_FINAL_LAYER,
    transpose_j: bool = False,
    preconverted: bool = False,
) -> np.ndarray:
    downs_np = down_proj_by_layer if preconverted else {int(L): pdc._to_numpy_f64(w) for L, w in down_proj_by_layer.items()}
    j_np = (
        j_by_layer
        if (preconverted or j_by_layer is None)
        else {int(L): pdc._to_numpy_f64(j) for L, j in j_by_layer.items()}
    )
    rows = []
    for s in items:
        L = int(s["layer"])
        idx = int(s["idx"])
        v = downs_np[L][:, idx]
        if j_np is not None and L != final_layer and L in j_np:
            mat = j_np[L].T if transpose_j else j_np[L]
            v = mat @ v
        rows.append(v)
    if not rows:
        d = next(iter(downs_np.values())).shape[0]
        return np.zeros((0, d), dtype=np.float64)
    return np.stack(rows, axis=0)


def compute_subspace_coverage_and_overlap(
    set_s: Sequence[Mapping[str, Any]],
    set_r: Sequence[Mapping[str, Any]],
    down_proj_by_layer: Mapping[int, Any],
    *,
    j_by_layer: Mapping[int, Any] | None = None,
    final_layer: int = LLAMA31_8B_FINAL_LAYER,
    transpose_j: bool = False,
    preconverted: bool = False,
) -> dict[str, Any]:
    """Compute principal-angle overlap ``O(S, R)`` and exact write-energy coverage ``C(R <- S)``
    (fraction of R's total squared write-vector norm lying inside span(S)) in raw or transported space.
    Set ``preconverted=True`` when passing pre-converted float64 numpy arrays inside tight loops (P2-4).
    """
    mat_s = _gather_transported_vectors(
        set_s, down_proj_by_layer, j_by_layer, final_layer=final_layer, transpose_j=transpose_j, preconverted=preconverted
    )
    mat_r = _gather_transported_vectors(
        set_r, down_proj_by_layer, j_by_layer, final_layer=final_layer, transpose_j=transpose_j, preconverted=preconverted
    )
    if mat_s.shape[0] == 0 or mat_r.shape[0] == 0:
        return {
            "overlap_O_S_R": 0.0,
            "energy_coverage_C_R_from_S": 0.0,
            "cos_theta1": 0.0,
            "cos_mean": 0.0,
            "cos_spectrum": [],
        }

    q_s, r_s = np.linalg.qr(mat_s.T, mode="reduced")
    q_r, r_r = np.linalg.qr(mat_r.T, mode="reduced")
    q_s = q_s[:, np.abs(np.diag(r_s)) > 1e-10]
    q_r = q_r[:, np.abs(np.diag(r_r)) > 1e-10]
    if q_s.shape[1] == 0 or q_r.shape[1] == 0:
        return {
            "overlap_O_S_R": 0.0,
            "energy_coverage_C_R_from_S": 0.0,
            "cos_theta1": 0.0,
            "cos_mean": 0.0,
            "cos_spectrum": [],
        }
    sv = np.clip(np.linalg.svd(q_s.T @ q_r, compute_uv=False), 0.0, 1.0)
    # Subspace overlap O(S, R) = mean(cos^2(theta_i)) over min(dim S, dim R)
    overlap = float(np.mean(sv ** 2))
    # Write-energy coverage C(R <- S) = ||P_S V_R^T||_F^2 / ||V_R^T||_F^2
    proj_r = q_s @ (q_s.T @ mat_r.T)
    denom = float(np.sum(mat_r ** 2))
    coverage = float(np.sum(proj_r ** 2) / max(denom, 1e-12))
    return {
        "overlap_O_S_R": round(overlap, 6),
        "energy_coverage_C_R_from_S": round(coverage, 6),
        "cos_theta1": round(float(sv[0]), 6),
        "cos_mean": round(float(np.mean(sv)), 6),
        "cos_spectrum": [round(float(x), 6) for x in sv],
    }


def compute_write_space_svd(
    items: Sequence[Mapping[str, Any]],
    down_proj_by_layer: Mapping[int, Any],
    *,
    j_by_layer: Mapping[int, Any] | None = None,
    final_layer: int = LLAMA31_8B_FINAL_LAYER,
    top_k: int = 5,
    transpose_j: bool = False,
) -> dict[str, Any]:
    """Compute top-k right singular vectors (unit directions in residual space) & participation ratio."""
    mat = _gather_transported_vectors(
        items, down_proj_by_layer, j_by_layer, final_layer=final_layer, transpose_j=transpose_j
    )
    if mat.shape[0] == 0:
        return {"vectors": np.zeros((0, 0)), "singular_values": [], "explained_variance_ratio": [], "participation_ratio": 0.0}
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    e = s ** 2
    tot_e = float(np.sum(e))
    evr = (e / max(tot_e, 1e-12)).tolist()
    pr = float((tot_e ** 2) / max(float(np.sum(e ** 2)), 1e-12))
    k = min(int(top_k), vt.shape[0])
    return {
        "vectors": vt[:k],
        "singular_values": [round(float(x), 6) for x in s[:k]],
        "explained_variance_ratio": [round(float(x), 6) for x in evr[:k]],
        "participation_ratio": round(pr, 4),
    }


def compute_active_write_svd(
    delta_a_mat: np.ndarray,
    transported_cols: np.ndarray,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute exact singular-value spectrum of ``W(t) = sum_i Δa_i(t) d_i`` without materializing ``[T, D]``.

    Uses thin QR ``transported_cols = Q_D R_D`` so ``Z = delta_a_mat @ R_D.T`` has identical singular values
    to ``W = delta_a_mat @ transported_cols.T`` in ``O(T K^2 + D K^2)``.

    Args:
        delta_a_mat: float array ``[T, K]`` of signed activation shifts across ``T`` tokens.
        transported_cols: float array ``[D, K]`` of frozen write columns in the target space.
        top_k: maximum number of singular values / ratios to return.
    """
    da = np.asarray(delta_a_mat, dtype=np.float64)
    dc = np.asarray(transported_cols, dtype=np.float64)
    if da.ndim != 2 or dc.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got delta_a={da.shape}, cols={dc.shape}")
    if da.shape[1] != dc.shape[1]:
        raise ValueError(f"Neuron count mismatch: delta_a has K={da.shape[1]}, cols has K={dc.shape[1]}")

    t_tok, k_neu = da.shape

    def _empty_block() -> dict[str, Any]:
        return {
            "singular_values": [],
            "explained_variance_ratio": [],
            "participation_ratio": 0.0,
            "top1_energy": 0.0,
            "top2_energy": 0.0,
            "total_energy": 0.0,
        }

    if t_tok == 0 or k_neu == 0 or dc.shape[0] == 0:
        return {
            "n_tokens": int(t_tok),
            "n_neurons": int(k_neu),
            "uncentered": _empty_block(),
            "centered": _empty_block(),
        }

    _, r_d = np.linalg.qr(dc, mode="reduced")

    def _spec(mat_a: np.ndarray) -> dict[str, Any]:
        z = mat_a @ r_d.T  # [T, r]
        s = np.linalg.svd(z, compute_uv=False)
        e = s ** 2
        tot_e = float(np.sum(e))
        if tot_e <= 1e-24:
            return _empty_block()
        evr = e / tot_e
        pr = float((tot_e ** 2) / max(float(np.sum(e ** 2)), 1e-36))
        kk = min(int(top_k), len(s))
        return {
            "singular_values": [round(float(x), 6) for x in s[:kk]],
            "explained_variance_ratio": [round(float(x), 6) for x in evr[:kk]],
            "participation_ratio": round(pr, 4),
            "top1_energy": round(float(evr[0]), 6),
            "top2_energy": round(float(np.sum(evr[:2])), 6),
            "total_energy": round(tot_e, 6),
        }

    da_centered = da - np.mean(da, axis=0, keepdims=True)
    return {
        "n_tokens": int(t_tok),
        "n_neurons": int(k_neu),
        "uncentered": _spec(da),
        "centered": _spec(da_centered),
    }


# ==============================================================================
# 9. Wave 0 Diagnostics: Data Dir Resolution, Extended Token Profile & Forward KL
# ==============================================================================

EXTENDED_TOKEN_CATEGORIES: tuple[str, ...] = (
    "eos_eot",
    "delimiters",
    "post_answer_trailing_numbers",
    "post_answer_prose",
    "final_answer_number",
    "intermediate_digits",
    "arithmetic_ops",
    "conclusion_markers",
    "intro_prose",
    "intermediate_prose",
)

_CONCLUSION_WORDS: frozenset[str] = frozenset({
    "therefore", "thus", "so", "hence", "final", "answer", "total", "overall", "result", "equals", "altogether",
})

_NUM_CLEAN_RE = re.compile(r"^-?\d[\d,]*(?:\.\d+)?$")
_ANY_NUM_SPAN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def ensure_file_present_from_mirror(local_file: str | Path, mirror_file: str | Path | None) -> bool:
    """Restore a single missing file from persistent mirror (e.g. fresh Pod after maintenance)."""
    lf = Path(local_file)
    if lf.is_file():
        return True
    if mirror_file is not None:
        mf = Path(mirror_file)
        if mf.is_file():
            mirror_file_bytes(mf, lf)
            return True
    return False


def is_sealed_unit_intact(unit_dir: str | Path) -> bool:
    """Verify a unit's ``complete.json`` seal and every sealed file SHA-256 without requiring caller-known identity."""
    u = Path(unit_dir)
    cpath = u / "complete.json"
    if not cpath.is_file():
        return False
    try:
        data = json.loads(cpath.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict) or not data.get("identity_sha256"):
        return False
    return is_unit_complete(u, expected_identity_sha256=str(data["identity_sha256"]))


def ensure_unit_present_from_mirror(
    local_dir: str | Path,
    mirror_dir: str | Path | None,
    *,
    required_rel_files: Sequence[str] = (),
    require_complete_seal: bool = True,
) -> bool:
    """Ensure a local work-unit directory exists, restoring from persistent mirror if missing.

    By default (``require_complete_seal=True``), refuses to restore any mirror directory that
    lacks a valid ``complete.json`` seal or fails SHA-256 verification on any sealed file.
    """
    ld = Path(local_dir)
    if required_rel_files:
        if all((ld / rel).is_file() for rel in required_rel_files):
            return True
    elif ld.is_dir() and any(ld.iterdir()):
        return True

    if mirror_dir is None:
        return False
    md = Path(mirror_dir)
    if not md.is_dir():
        return False
    if required_rel_files and not all((md / rel).is_file() for rel in required_rel_files):
        return False
    if require_complete_seal:
        if not is_sealed_unit_intact(md):
            return False
    elif (md / "complete.json").is_file() and not is_sealed_unit_intact(md):
        return False
    mirror_dir_bytes(md, ld)
    if required_rel_files:
        return all((ld / rel).is_file() for rel in required_rel_files)
    return ld.is_dir() and any(ld.iterdir())


def ensure_base_model_present(
    model_dir: str | Path,
    *,
    repo_id: str = LLAMA31_8B_REPO,
    revision: str = LLAMA31_8B_REV,
    cache_dir: str = "/root/.hf_cache",
) -> Path:
    """Ensure the pinned base model weights and tokenizer exist in ``model_dir``.

    Returns immediately when ``config.json``, non-empty ``tokenizer_config.json``, and at least
    one ``.safetensors`` shard are already present; otherwise downloads via ``snapshot_download``
    using ``cache_dir`` on local NVMe (never ``/workspace``).
    """
    md = Path(model_dir)
    cfg = md / "config.json"
    tok_cfg = md / "tokenizer_config.json"
    has_weights = md.is_dir() and any(md.glob("*.safetensors"))
    if (
        cfg.is_file()
        and cfg.stat().st_size > 0
        and tok_cfg.is_file()
        and tok_cfg.stat().st_size > 0
        and has_weights
    ):
        return md

    from huggingface_hub import snapshot_download

    md.mkdir(parents=True, exist_ok=True)
    print(f"[model] Downloading pinned {repo_id}@{revision[:10]} -> {md} ...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(md),
        cache_dir=str(cache_dir),
        token=resolve_hf_token(),
        ignore_patterns=["original/*", "*.pth"],
    )
    if not (cfg.is_file() and cfg.stat().st_size > 0 and tok_cfg.is_file() and tok_cfg.stat().st_size > 0):
        raise RuntimeError(f"Base model download incomplete or corrupted under {md}")
    return md


def resolve_regime_data_dir(regime: str, data_dir: str | Path, work_root: str | Path) -> Path:
    """Resolve the directory holding ``{regime}_train.jsonl`` / ``{regime}_val.jsonl``.

    Uses ``PHASE_E_REGIME_SPECS[regime]["data_subdir"]`` instead of hardcoding regime names.
    If that subdir is not ``"data"`` and neither split exists in ``data_dir``, falls back to
    ``{work_root}/{data_subdir}`` when it exists; otherwise returns ``Path(data_dir)``.
    """
    d_path = Path(data_dir)
    if (d_path / f"{regime}_train.jsonl").exists() or (d_path / f"{regime}_val.jsonl").exists():
        return d_path
    sub = regime_data_subdir(regime) if str(regime) in PHASE_E_REGIME_SPECS else "data"
    if sub != "data":
        alt = Path(work_root) / sub
        if alt.is_dir():
            return alt
    return d_path


def ensure_regime_data_files_from_mirror(
    regime: str,
    data_dir: str | Path,
    work_root: str | Path,
    mirror_root: str | Path | None,
    *,
    splits: Sequence[str] = ("train", "val"),
) -> Path:
    """Resolve ``regime``'s data directory and restore missing ``{regime}_{split}.jsonl`` files
    from ``mirror_root`` on fresh Pods using ``PHASE_E_REGIME_SPECS``.
    """
    resolved = resolve_regime_data_dir(regime, data_dir, work_root)
    if mirror_root is not None:
        sub = regime_data_subdir(regime) if str(regime) in PHASE_E_REGIME_SPECS else "data"
        m_data_dir = Path(mirror_root) / sub
        if (
            sub != "data"
            and resolved == Path(data_dir)
            and not any((resolved / f"{regime}_{sp}.jsonl").exists() for sp in splits)
        ):
            resolved = Path(work_root) / sub
        for sp in splits:
            ensure_file_present_from_mirror(
                resolved / f"{regime}_{sp}.jsonl",
                m_data_dir / f"{regime}_{sp}.jsonl",
            )
    return resolved


def _parse_num_float(s: str | None) -> float | None:
    if s is None:
        return None
    raw = str(s)
    if "####" in raw:
        raw = raw.split("####")[-1]
    raw = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _find_last_boxed_inner_span(text: str) -> tuple[int, int, int] | None:
    """Locate the last ``\\boxed{...}`` expression using balanced brace scanning.

    Returns ``(inner_start, inner_end, close_brace_end)`` or ``None`` if absent/unclosed.
    """
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    inner_start = start + len(marker)
    depth = 1
    i = inner_start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return inner_start, i, i + 1
        i += 1
    return None


def classify_extended_response_tokens(
    token_ids: Sequence[int],
    token_strs: Sequence[str],
    *,
    gold_str: str | None = None,
    answer_format: str = "gsm8k_numeric",
    special_ids: set[int] | frozenset[int] = LLAMA3_SPECIAL_IDS,
) -> list[str]:
    """Classify each response token into exactly 1 of 10 disjoint roles in ``EXTENDED_TOKEN_CATEGORIES``.

    Distinguishes ``final_answer_number`` from ``post_answer_trailing_numbers`` and
    ``post_answer_prose`` inside the final paragraph (capturing both trailing numbers and the
    stop-vs-continue prose immediately following the answer) alongside ``eos_eot``,
    ``delimiters``, ``arithmetic_ops``, ``intermediate_digits``, ``conclusion_markers``,
    ``intro_prose``, and ``intermediate_prose``.

    For ``answer_format="math500_boxed"`` (or non-numeric ``gold_str`` containing ``\\boxed{...}``),
    uses balanced brace scanning on the last ``\\boxed{...}`` span so non-numeric LaTeX answers
    like ``\\frac{3}{4}`` are labeled ``final_answer_number`` rather than falling back to the last
    number in the response.
    """
    n = len(token_ids)
    if n != len(token_strs):
        raise ValueError(f"token_ids ({n}) and token_strs ({len(token_strs)}) length mismatch")
    if n == 0:
        return []

    # 1. Identify non-special end and final paragraph boundary (last blank-line break "\n\n")
    non_special_end = n
    while non_special_end > 0 and int(token_ids[non_special_end - 1]) in special_ids:
        non_special_end -= 1

    # Reconstruct character offsets over token_strs[:non_special_end] to find the final paragraph cleanly
    full_chars: list[str] = []
    tok_char_starts: list[int] = []
    tok_char_ends: list[int] = []
    cursor = 0
    for i in range(n):
        s = "" if int(token_ids[i]) in special_ids else (token_strs[i] or "")
        tok_char_starts.append(cursor)
        full_chars.append(s)
        cursor += len(s)
        tok_char_ends.append(cursor)
    full_text = "".join(full_chars)
    trimmed_end = len(full_text.rstrip())

    # Find last blank-line split before trimmed_end; fall back to last single newline if none
    final_para_char_start = 0
    if trimmed_end > 0:
        body = full_text[:trimmed_end]
        matches = list(re.finditer(r"\n[ \t]*\n+", body))
        if matches:
            final_para_char_start = matches[-1].end()
        else:
            nl = body.rfind("\n")
            if nl >= 0:
                final_para_char_start = nl + 1

    # 2. Locate answer span (MATH-500 \boxed{...} OR GSM8K numeric span in final paragraph)
    gold_val = _parse_num_float(gold_str)
    boxed_span = (
        _find_last_boxed_inner_span(full_text[:trimmed_end])
        if (answer_format == "math500_boxed" or (gold_val is None and "\\boxed{" in full_text[:trimmed_end]))
        else None
    )
    ans_char_start: int | None = None
    ans_char_end: int | None = None
    post_ans_start: int | None = None
    is_boxed_mode = boxed_span is not None
    if boxed_span is not None:
        ans_char_start, ans_char_end, post_ans_start = boxed_span
    else:
        final_para_text = full_text[final_para_char_start:trimmed_end]
        num_spans: list[tuple[int, int, float | None]] = []
        for m in _ANY_NUM_SPAN_RE.finditer(final_para_text):
            val = _parse_num_float(m.group(0))
            num_spans.append((final_para_char_start + m.start(), final_para_char_start + m.end(), val))

        ans_span_idx: int | None = None
        if num_spans:
            if gold_val is not None:
                # Prefer last occurrence in final paragraph matching gold_val
                for si in range(len(num_spans) - 1, -1, -1):
                    sv = num_spans[si][2]
                    if sv is not None and abs(sv - gold_val) <= 1e-6 * max(1.0, abs(gold_val)):
                        ans_span_idx = si
                        break
            if ans_span_idx is None:
                ans_span_idx = len(num_spans) - 1

        if ans_span_idx is not None:
            ans_char_start = num_spans[ans_span_idx][0]
            ans_char_end = num_spans[ans_span_idx][1]
            post_ans_start = ans_char_end

    # 3. Intro boundary: first 15% of tokens OR through first sentence terminator
    intro_limit = max(1, int(math.ceil(0.15 * n)))
    first_sent_end = n
    for i in range(n):
        if int(token_ids[i]) in special_ids:
            continue
        st = (token_strs[i] or "").strip()
        if st.endswith((".", "!", "?")) or "\n" in (token_strs[i] or ""):
            first_sent_end = i + 1
            break
    intro_end = max(intro_limit, min(first_sent_end, int(math.ceil(0.35 * n))))

    # 4. Classify each token in strict priority order
    cats: list[str] = []
    for i, (tid, raw_s) in enumerate(zip(token_ids, token_strs)):
        if int(tid) in special_ids:
            cats.append("eos_eot")
            continue
        s = raw_s or ""
        stripped = s.strip()
        cs = tok_char_starts[i]
        ce = tok_char_ends[i]
        in_final_para = (ce > final_para_char_start) and (cs < trimmed_end)

        # Delimiters: whitespace/newline-only or structural markup
        if (
            stripped == ""
            and ("\n" in s or "\r" in s)
        ) or (
            any(ch in s for ch in ("\\", "*", "#", "[", "]", "{", "}", "<", ">"))
            or "boxed" in s
            or stripped in ("---", "___")
        ):
            cats.append("delimiters")
            continue

        # In MATH-500 \boxed{...} mode, non-delimiter tokens inside the box belong to final_answer_number
        if is_boxed_mode and ans_char_start is not None and ans_char_end is not None:
            if cs < ans_char_end and ce > ans_char_start:
                cats.append("final_answer_number")
                continue

        # Check if this token overlaps a digit run
        has_digit = any(ch.isdigit() for ch in stripped)
        is_num_tok = has_digit and all(ch in "0123456789.,-+−$%" for ch in stripped)

        if is_num_tok:
            if in_final_para and ans_char_start is not None and ans_char_end is not None and post_ans_start is not None:
                if cs >= post_ans_start:
                    cats.append("post_answer_trailing_numbers")
                    continue
                if cs < ans_char_end and ce > ans_char_start:
                    cats.append("final_answer_number")
                    continue
            cats.append("intermediate_digits")
            continue

        # Arithmetic operators (excluding lone sentence punctuation)
        if stripped and all(ch in "+-*/=×÷$%()−" for ch in stripped):
            cats.append("arithmetic_ops")
            continue

        # Post-answer prose inside final paragraph (exact stop-vs-continue tokens right after answer)
        if in_final_para and post_ans_start is not None and cs >= post_ans_start:
            cats.append("post_answer_prose")
            continue

        # Conclusion markers: lexical conclusion words or prose inside final paragraph before final answer
        low_clean = stripped.lower().strip(".,:;!?\"'")
        if (
            low_clean in _CONCLUSION_WORDS
            or (in_final_para and (ans_char_start is None or cs < ans_char_start) and bool(stripped))
        ):
            cats.append("conclusion_markers")
            continue

        # Intro vs intermediate prose
        if i < intro_end:
            cats.append("intro_prose")
        else:
            cats.append("intermediate_prose")

    return cats


def _summarize_bin(
    d_vals: np.ndarray,
    total_n: float,
    s_vals: np.ndarray | None = None,
) -> dict[str, Any]:
    nt = int(d_vals.size)
    if nt == 0:
        out: dict[str, Any] = {
            "n_tokens": 0,
            "frac_tokens": 0.0,
            "mean_d": 0.0,
            "contrib_A": 0.0,
            "pos_contrib": 0.0,
            "neg_contrib": 0.0,
        }
        if s_vals is not None:
            out.update({"sparse_mean_d": 0.0, "sparse_contrib_A": 0.0, "recovery": None})
        return out
    d_sum = float(np.sum(d_vals))
    d_pos = float(np.sum(np.maximum(d_vals, 0.0)))
    d_neg = float(np.sum(np.maximum(-d_vals, 0.0)))
    out = {
        "n_tokens": nt,
        "frac_tokens": round(nt / total_n, 6),
        "mean_d": float(d_sum / nt),
        "contrib_A": float(d_sum / total_n),
        "pos_contrib": float(d_pos / total_n),
        "neg_contrib": float(d_neg / total_n),
    }
    if s_vals is not None:
        s_sum = float(np.sum(s_vals))
        out["sparse_mean_d"] = float(s_sum / nt)
        out["sparse_contrib_A"] = float(s_sum / total_n)
        out["recovery"] = float(s_sum / d_sum) if abs(d_sum) > 1e-12 else None
    return out


def compute_extended_token_profile(problems: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact additive 9-role + 10-decile + tail-window profile, +/- cancellation split,
    and scale-free token participation ratio ``PR_token`` (``f_tok = PR_token / N``).

    Each item in ``problems`` requires ``g_dense`` (list[float]) and ``ext_cats`` (list[str]);
    may optionally include ``g_sparse`` (list[float]).
    """
    if not problems:
        raise ValueError("compute_extended_token_profile requires at least one problem")

    has_sparse = all(p.get("g_sparse") is not None for p in problems)
    all_d_chunks: list[np.ndarray] = []
    all_s_chunks: list[np.ndarray] = []
    cat_d_lists: dict[str, list[float]] = {c: [] for c in EXTENDED_TOKEN_CATEGORIES}
    cat_s_lists: dict[str, list[float]] = {c: [] for c in EXTENDED_TOKEN_CATEGORIES}
    dec_d_lists: list[list[float]] = [[] for _ in range(10)]
    dec_s_lists: list[list[float]] = [[] for _ in range(10)]
    tail16_d: list[float] = []
    tail16_s: list[float] = []
    tail32_d: list[float] = []
    tail32_s: list[float] = []
    prob_pos_sums: list[float] = []

    for p in problems:
        gd = np.asarray(p["g_dense"], dtype=np.float64)
        cats = p["ext_cats"]
        if gd.shape[0] != len(cats):
            raise ValueError(f"g_dense ({gd.shape[0]}) and ext_cats ({len(cats)}) length mismatch")
        gs = np.asarray(p["g_sparse"], dtype=np.float64) if has_sparse else None
        if gs is not None and gs.shape[0] != gd.shape[0]:
            raise ValueError(f"g_sparse ({gs.shape[0]}) and g_dense ({gd.shape[0]}) length mismatch")

        all_d_chunks.append(gd)
        if gs is not None:
            all_s_chunks.append(gs)
        prob_pos_sums.append(float(np.sum(np.maximum(gd, 0.0))))

        t_len = gd.shape[0]
        for t in range(t_len):
            c = str(cats[t])
            if c not in cat_d_lists:
                raise ValueError(f"Unknown extended token category {c!r}")
            cat_d_lists[c].append(float(gd[t]))
            dec_idx = min(9, int((t * 10) // max(t_len, 1)))
            dec_d_lists[dec_idx].append(float(gd[t]))
            if gs is not None:
                cat_s_lists[c].append(float(gs[t]))
                dec_s_lists[dec_idx].append(float(gs[t]))

        if t_len > 0:
            tail16_d.extend(gd[max(0, t_len - 16):].tolist())
            tail32_d.extend(gd[max(0, t_len - 32):].tolist())
            if gs is not None:
                tail16_s.extend(gs[max(0, t_len - 16):].tolist())
                tail32_s.extend(gs[max(0, t_len - 32):].tolist())

    all_d = np.concatenate(all_d_chunks) if all_d_chunks else np.zeros((0,), dtype=np.float64)
    all_s = np.concatenate(all_s_chunks) if (has_sparse and all_s_chunks) else None
    n_tok = int(all_d.size)
    if n_tok <= 0:
        raise ValueError("Total supervised tokens must be > 0")
    total_n = float(n_tok)

    d_pos_arr = np.maximum(all_d, 0.0)
    d_neg_arr = np.maximum(-all_d, 0.0)
    delta_net = float(np.sum(all_d) / total_n)
    delta_pos = float(np.sum(d_pos_arr) / total_n)
    delta_neg = float(np.sum(d_neg_arr) / total_n)
    cancel_block: dict[str, Any] = {
        "delta_net": delta_net,
        "delta_pos": delta_pos,
        "delta_neg": delta_neg,
        "gross_movement": float(delta_pos + delta_neg),
        "cancel_ratio": float(delta_neg / delta_pos) if delta_pos > 1e-12 else None,
        "frac_pos_tokens": float(np.mean(all_d > 0.0)),
        "frac_neg_tokens": float(np.mean(all_d < 0.0)),
    }
    if all_s is not None:
        s_pos_arr = np.maximum(all_s, 0.0)
        s_neg_arr = np.maximum(-all_s, 0.0)
        s_net = float(np.sum(all_s) / total_n)
        s_pos = float(np.sum(s_pos_arr) / total_n)
        s_neg = float(np.sum(s_neg_arr) / total_n)
        cancel_block.update({
            "sparse_delta_net": s_net,
            "sparse_delta_pos": s_pos,
            "sparse_delta_neg": s_neg,
            "sparse_cancel_ratio": float(s_neg / s_pos) if s_pos > 1e-12 else None,
            "overall_recovery": float(s_net / delta_net) if abs(delta_net) > 1e-12 else None,
        })

    # Concentration / PR_token on positive dense token gains (scale-invariant)
    sum_pos = float(np.sum(d_pos_arr))
    sum_pos_sq = float(np.sum(d_pos_arr ** 2))
    pr_token = float((sum_pos ** 2) / sum_pos_sq) if sum_pos_sq > 1e-24 else 0.0
    f_tok = float(pr_token / total_n)
    sorted_pos = np.sort(d_pos_arr)[::-1]
    cum_pos = np.cumsum(sorted_pos)

    def _top_share(frac: float) -> float:
        if sum_pos <= 1e-24:
            return 0.0
        k = max(1, int(math.ceil(frac * n_tok)))
        return float(cum_pos[min(k, n_tok) - 1] / sum_pos)

    sorted_prob_pos = np.sort(np.asarray(prob_pos_sums, dtype=np.float64))[::-1]
    tot_prob_pos = float(np.sum(sorted_prob_pos))
    if tot_prob_pos > 1e-24:
        cum_prob = np.cumsum(sorted_prob_pos) / tot_prob_pos
        n_prob_50 = int(np.searchsorted(cum_prob, 0.50) + 1)
    else:
        n_prob_50 = 0

    concentration: dict[str, Any] = {
        "pr_token": pr_token,
        "f_tok": f_tok,
        "top_1pct_share": _top_share(0.01),
        "top_5pct_share": _top_share(0.05),
        "top_10pct_share": _top_share(0.10),
        "n_problems_for_50pct_pos": n_prob_50,
    }

    position_bins: dict[str, Any] = {}
    dec_sum = 0.0
    for bi in range(10):
        dv = np.asarray(dec_d_lists[bi], dtype=np.float64)
        sv = np.asarray(dec_s_lists[bi], dtype=np.float64) if has_sparse else None
        blk = _summarize_bin(dv, total_n, sv)
        position_bins[f"decile_{bi}"] = blk
        dec_sum += blk["contrib_A"]
    position_bins["final_16_tokens"] = _summarize_bin(
        np.asarray(tail16_d, dtype=np.float64),
        total_n,
        np.asarray(tail16_s, dtype=np.float64) if has_sparse else None,
    )
    position_bins["final_32_tokens"] = _summarize_bin(
        np.asarray(tail32_d, dtype=np.float64),
        total_n,
        np.asarray(tail32_s, dtype=np.float64) if has_sparse else None,
    )

    ext_categories: dict[str, Any] = {}
    cat_sum = 0.0
    for c in EXTENDED_TOKEN_CATEGORIES:
        dv = np.asarray(cat_d_lists[c], dtype=np.float64)
        sv = np.asarray(cat_s_lists[c], dtype=np.float64) if has_sparse else None
        blk = _summarize_bin(dv, total_n, sv)
        ext_categories[c] = blk
        cat_sum += blk["contrib_A"]

    return {
        "n_problems": len(problems),
        "n_tokens": n_tok,
        "pos_neg_cancellation": cancel_block,
        "concentration": concentration,
        "position_bins": position_bins,
        "extended_categories": ext_categories,
        "decile_additivity_error": float(abs(dec_sum - delta_net)),
        "category_additivity_error": float(abs(cat_sum - delta_net)),
    }


def compute_prefix_kl_recovery(
    kl_d_vs_base_per_prob: Sequence[float],
    kl_d_vs_sparse_per_prob: Sequence[float],
    tok_counts_per_prob: Sequence[int],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Token-weighted Dense-to-Sparse Forward-KL recovery with paired problem-level bootstrap CIs."""
    d0 = np.asarray(kl_d_vs_base_per_prob, dtype=np.float64)
    ds = np.asarray(kl_d_vs_sparse_per_prob, dtype=np.float64)
    tc = np.asarray(tok_counts_per_prob, dtype=np.float64)
    if not (d0.shape == ds.shape == tc.shape) or d0.size == 0:
        raise ValueError("kl_d_vs_base, kl_d_vs_sparse, and tok_counts must have identical non-empty 1D shapes")
    tot_tok = float(np.sum(tc))
    if tot_tok <= 0.0:
        raise ValueError("Total token count must be > 0")

    den_sum = float(np.sum(d0))
    num_sum = float(np.sum(ds))
    den_mean = den_sum / tot_tok
    num_mean = num_sum / tot_tok
    rec = (1.0 - (num_sum / den_sum)) if den_sum > 1e-12 else None

    ci_den = ci_num = ci_rec = None
    n_prob = int(d0.size)
    if n_prob >= 2 and int(n_bootstrap) > 0:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n_prob, size=(int(n_bootstrap), n_prob))
        b_tok = np.maximum(tc[idx].sum(axis=1), 1.0)
        b_d0 = d0[idx].sum(axis=1)
        b_ds = ds[idx].sum(axis=1)
        b_den = b_d0 / b_tok
        b_num = b_ds / b_tok
        ci_den = [float(np.percentile(b_den, 2.5)), float(np.percentile(b_den, 97.5))]
        ci_num = [float(np.percentile(b_num, 2.5)), float(np.percentile(b_num, 97.5))]
        with np.errstate(divide="ignore", invalid="ignore"):
            b_rec = np.where(b_d0 > 1e-12, 1.0 - (b_ds / b_d0), np.nan)
        finite = b_rec[np.isfinite(b_rec)]
        if finite.size > 0:
            ci_rec = [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]

    return {
        "n_problems": n_prob,
        "n_tokens": int(round(tot_tok)),
        "kl_dense_vs_base": float(den_mean),
        "kl_dense_vs_sparse": float(num_mean),
        "kl_recovery": float(rec) if rec is not None else None,
        "kl_dense_vs_base_ci95": ci_den,
        "kl_dense_vs_sparse_ci95": ci_num,
        "kl_recovery_ci95": ci_rec,
    }
