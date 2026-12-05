"""One-Sided TIS-CISPO sparse-rewiring training loop for Offline GRPO (with Online GRPO seam).

Design & spec: ``.scratch/sparse-rewiring-offline-grpo/{design.md,spec.md}``.
Carries over every safety check from ``rewire_training.train_rewire``:
- FP32 check across all parameters
- Context-limit refusal (never truncate or skip; ``model_context_limit`` is required)
- Required ``expected_base_sha256`` check on real runs (only ``execution_kind='cpu-fixture'`` may omit it)
- Step-0 zero-change assertion (every read coefficient ``B`` / ``W`` is exact zero)
- Frozen base-weight hash check before training, at every checkpoint, and after training
- ``gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})``
- ``AdamW(..., foreach=False)``
- Full determinism: ``torch.use_deterministic_algorithms(True)`` and ``CUBLAS_WORKSPACE_CONFIG`` on CUDA
- Unclipped Hard-Concrete masks (``mask_lr = 0.1``) + read-only gradient clipping (``max_grad_norm = 1.0``)

Addresses all four Hard-Concrete + GRPO clashes:
1. ``GRPOWindowBatch.pre_drawn_u`` seam lets future Online GRPO inject rollout ``u`` via ``SharedMaskCache.set_group_u``.
2. One-Sided TIS-CISPO (``w = detach(min(rho, tis_cap))``) keeps gradients alive on winners above ``tis_cap`` while
   smoothly bounding negative advantages as ``pi -> 0`` over 16 epochs.
3. 3-Act schedule (warmup -> sparsify gated on active groups -> binary freeze after ``freeze_step``) + exact
   zero-advantage draw skipping.
4. Fixed pool-mean window token denominator ``d_const_tokens`` (Dr. GRPO).
"""
from __future__ import annotations

import math
import os
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from pilot_eval import attribution_units as au
from pilot_eval import grpo_algorithm as ga
from pilot_eval import hard_concrete as hc
from pilot_eval import rewire_dynamics as rd
from pilot_eval import rewire_module as rm
from pilot_eval import rewire_training as rt
from pilot_eval import sft_backend as sb
from pilot_eval import sparse_rewiring_plan as sp


@dataclass
class GRPOWindowBatch:
    """One 8-prompt GRPO window ready for masked TIS-CISPO forward/backward."""

    step: int
    prompt_ids: list[str]
    prompt_token_ids: list[list[int]]
    completion_token_ids: list[list[int]]
    advantages: list[float]
    ref_log_probs: list[list[float]]
    dead_group_fraction: float
    active_group_fraction: float
    mask_groups: list[tuple[int, int]]
    pre_drawn_u: list[dict[int, torch.Tensor]] | None = None


class GRPOWindowSource(Protocol):
    """Data-source seam separating Offline pool windows from future Online rollout generation."""

    def get_window(
        self,
        step: int,
        model: torch.nn.Module,
        mask_cache: hc.SharedMaskCache,
    ) -> GRPOWindowBatch:
        ...


class OfflinePoolWindowSource:
    """Serves pre-verified 8-prompt × 8-draw windows from a sealed Offline GRPO pool."""

    def __init__(
        self,
        pool_windows: Sequence[Sequence[Mapping[str, Any]]],
        step_window_ids: Sequence[Sequence[str]],
        ref_log_probs: Mapping[str, Sequence[float]],
        *,
        prompts_per_mask: int = hc.DEFAULT_GROUP_SIZE,
    ) -> None:
        self.by_id: dict[str, Mapping[str, Any]] = {
            str(q['id']): q for win in pool_windows for q in win
        }
        self.step_window_ids = [list(w) for w in step_window_ids]
        self.ref_log_probs = {str(k): [float(x) for x in v] for k, v in ref_log_probs.items()}
        self.prompts_per_mask = int(prompts_per_mask)
        if self.prompts_per_mask < 1:
            raise ValueError(f'prompts_per_mask must be >= 1, got {prompts_per_mask}')
        for win_ids in self.step_window_ids:
            for qid in win_ids:
                if qid not in self.by_id:
                    raise ValueError(f'step window references unknown question id {qid!r}')
                for draw in self.by_id[qid]['draws']:
                    did = str(draw['draw_id'])
                    if did not in self.ref_log_probs:
                        raise ValueError(f'missing precomputed ref_log_probs for draw {did!r}')
                    if len(self.ref_log_probs[did]) != len(draw['generated_token_ids']):
                        raise ValueError(f'ref_log_probs length mismatch for draw {did!r}')

    def get_window(
        self,
        step: int,
        model: torch.nn.Module,
        mask_cache: hc.SharedMaskCache,
    ) -> GRPOWindowBatch:
        del model, mask_cache
        if not 1 <= int(step) <= len(self.step_window_ids):
            raise ValueError(f'step {step} outside 1..{len(self.step_window_ids)}')
        qids = self.step_window_ids[int(step) - 1]
        prompt_token_ids: list[list[int]] = []
        completion_token_ids: list[list[int]] = []
        ref_lps: list[list[float]] = []
        effective_rewards: list[float] = []

        for qid in qids:
            row = self.by_id[qid]
            prompt_token_ids.append([int(t) for t in row['input_ids']])
            draws = sorted(row['draws'], key=lambda d: int(d['draw_index']))
            if len(draws) != 8:
                raise ValueError(f'question {qid!r} must have 8 draws, got {len(draws)}')
            for draw in draws:
                completion_token_ids.append([int(t) for t in draw['generated_token_ids']])
                ref_lps.append(list(self.ref_log_probs[str(draw['draw_id'])]))
                effective_rewards.append(0.0 if bool(draw['capped']) else float(draw['reward_v3']))

        advantages = ga.group_advantages(effective_rewards)
        n_prompts = len(qids)
        dead_groups = sum(
            len(set(effective_rewards[i * 8:(i + 1) * 8])) == 1 for i in range(n_prompts)
        )
        dead_frac = dead_groups / float(n_prompts)
        mask_groups = hc.group_boundaries(n_prompts, self.prompts_per_mask)
        return GRPOWindowBatch(
            step=int(step),
            prompt_ids=list(qids),
            prompt_token_ids=prompt_token_ids,
            completion_token_ids=completion_token_ids,
            advantages=[float(a) for a in advantages],
            ref_log_probs=ref_lps,
            dead_group_fraction=float(dead_frac),
            active_group_fraction=float(1.0 - dead_frac),
            mask_groups=mask_groups,
            pre_drawn_u=None,
        )


def _right_pad_sequences(
    items: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Right-pad ``(prompt_ids, comp_ids)`` pairs with explicit ``attention_mask`` and ``position_ids``."""
    seqs = [list(p) + list(c) for p, c in items]
    width = max(len(s) for s in seqs)
    input_ids = torch.tensor(
        [s + [int(pad_token_id)] * (width - len(s)) for s in seqs],
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.tensor(
        [[1] * len(s) + [0] * (width - len(s)) for s in seqs],
        dtype=torch.long,
        device=device,
    )
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    spans = [(len(p), len(c)) for p, c in items]
    return input_ids, attention_mask, position_ids, spans


def _gather_completion_log_probs(
    logits: torch.Tensor,
    items: Sequence[tuple[Sequence[int], Sequence[int]]],
    spans: Sequence[tuple[int, int]],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    """Extract per-token log-probabilities over each completion span without touching pad tokens."""
    out: list[torch.Tensor] = []
    for idx, ((_, comp), (p_len, c_len)) in enumerate(zip(items, spans)):
        offset = p_len - 1
        selected = logits[idx, offset:offset + c_len].float().log_softmax(-1)
        targets = torch.tensor(comp, dtype=torch.long, device=device)
        lp = selected.gather(-1, targets[:, None]).squeeze(-1)
        out.append(lp)
    return out


def _save_rng_and_modes(model: torch.nn.Module) -> tuple[tuple[Any, ...], list[tuple[torch.nn.Module, bool]]]:
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    modes = [(m, m.training) for m in model.modules()]
    return rng, modes


def _restore_rng_and_modes(
    rng: tuple[Any, ...],
    modes: list[tuple[torch.nn.Module, bool]],
) -> None:
    for mod, was_train in modes:
        mod.training = was_train
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    if rng[3] is not None:
        torch.cuda.set_rng_state_all(rng[3])


def precompute_base_log_probs(
    model: torch.nn.Module,
    pool_windows: Sequence[Sequence[Mapping[str, Any]]],
    *,
    pad_token_id: int,
    batch_size: int = 8,
) -> dict[str, list[float]]:
    """Compute teacher-forced base-policy ``log mu(o_t)`` for every draw using ``rm.off(model)``."""
    if batch_size <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    flat: list[tuple[str, list[int], list[int]]] = []
    for win in pool_windows:
        for row in win:
            p_ids = [int(t) for t in row['input_ids']]
            for draw in sorted(row['draws'], key=lambda d: int(d['draw_index'])):
                flat.append((
                    str(draw['draw_id']),
                    p_ids,
                    [int(t) for t in draw['generated_token_ids']],
                ))
    if not flat:
        raise ValueError('pool_windows must contain at least one draw')

    rng, modes = _save_rng_and_modes(model)
    device = next(model.parameters()).device
    has_rewire = True
    try:
        rm.modules(model)
    except ValueError:
        has_rewire = False

    ordered = sorted(flat, key=lambda x: len(x[1]) + len(x[2]))
    raw_out: dict[str, list[float]] = {}
    try:
        model.eval()
        ctx = rm.off(model) if has_rewire else _NullContext()
        with ctx, torch.inference_mode():
            for start in range(0, len(ordered), int(batch_size)):
                chunk = ordered[start:start + int(batch_size)]
                pairs = [(p, c) for _, p, c in chunk]
                ids, att, pos, spans = _right_pad_sequences(pairs, pad_token_id=pad_token_id, device=device)
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits
                lps = _gather_completion_log_probs(logits, pairs, spans, device=device)
                for (did, _, _), lp in zip(chunk, lps):
                    if not bool(torch.isfinite(lp).all().item()):
                        raise ValueError(f'nonfinite base log_prob for draw {did}')
                    raw_out[did] = [float(x) for x in lp.cpu().tolist()]
    finally:
        _restore_rng_and_modes(rng, modes)
    return {did: raw_out[did] for did, _, _ in flat}


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def evaluate_tis_surrogate(
    model: torch.nn.Module,
    pool_windows: Sequence[Sequence[Mapping[str, Any]]],
    ref_log_probs: Mapping[str, Sequence[float]],
    *,
    tis_cap: float = 2.0,
    pad_token_id: int,
    batch_size: int = 8,
    deterministic_masks: bool = True,
) -> dict[str, Any]:
    """Evaluate bounded TIS surrogate ``J_TIS`` and empirical ``kl_k3`` under deterministic gates."""
    if batch_size <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    if not pool_windows:
        raise ValueError('pool_windows must not be empty')

    rng, modes = _save_rng_and_modes(model)
    prev_gates = None
    try:
        mods = rm.modules(model)
        if deterministic_masks:
            prev_gates = [m.gate for m in mods]
            rm.set_gate(model, None)
    except ValueError:
        mods = None

    flat: list[tuple[str, list[int], list[int], float, list[float]]] = []
    dead_groups = 0
    total_groups = 0
    for win in pool_windows:
        for row in win:
            total_groups += 1
            p_ids = [int(t) for t in row['input_ids']]
            draws = sorted(row['draws'], key=lambda d: int(d['draw_index']))
            eff = [0.0 if bool(d['capped']) else float(d['reward_v3']) for d in draws]
            if len(set(eff)) == 1:
                dead_groups += 1
            advs = ga.group_advantages(eff)
            for draw, adv in zip(draws, advs):
                did = str(draw['draw_id'])
                flat.append((
                    did,
                    p_ids,
                    [int(t) for t in draw['generated_token_ids']],
                    float(adv),
                    [float(x) for x in ref_log_probs[did]],
                ))

    device = next(model.parameters()).device
    total_tokens = 0
    active_tokens = 0
    tis_sum = 0.0
    kl_k3_sum = 0.0
    rho_sum = 0.0
    upper_clip_tok = 0
    low_rho_tok = 0

    ordered = sorted(flat, key=lambda x: len(x[1]) + len(x[2]))
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(ordered), int(batch_size)):
                chunk = ordered[start:start + int(batch_size)]
                pairs = [(p, c) for _, p, c, _, _ in chunk]
                ids, att, pos, spans = _right_pad_sequences(pairs, pad_token_id=pad_token_id, device=device)
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits
                lps = _gather_completion_log_probs(logits, pairs, spans, device=device)
                for (_, _, _, adv, ref_vals), lp in zip(chunk, lps):
                    n_tok = int(lp.numel())
                    total_tokens += n_tok
                    ref_t = torch.tensor(ref_vals, dtype=torch.float32, device=device)
                    log_ratio = (lp - ref_t).clamp(-30.0, 30.0)
                    rho = torch.exp(log_ratio)
                    kl_t = torch.exp(-log_ratio) + log_ratio - 1.0
                    kl_k3_sum += float(kl_t.sum().item())
                    rho_sum += float(rho.sum().item())
                    upper_clip_tok += int((rho > float(tis_cap)).sum().item())
                    low_rho_tok += int((rho < 0.1).sum().item())
                    if adv != 0.0:
                        active_tokens += n_tok
                        tis_t = torch.clamp(rho, max=float(tis_cap)) * adv
                        tis_sum += float(tis_t.sum().item())
    finally:
        if mods is not None and prev_gates is not None:
            for mod, g in zip(mods, prev_gates):
                mod.gate = g
        _restore_rng_and_modes(rng, modes)

    denom = float(max(total_tokens, 1))
    return {
        'tis_surrogate': tis_sum / denom,
        'kl_k3': kl_k3_sum / denom,
        'mean_rho': rho_sum / denom,
        'upper_clip_frac': upper_clip_tok / denom,
        'low_rho_frac': low_rho_tok / denom,
        'total_tokens': int(total_tokens),
        'active_tokens': int(active_tokens),
        'dead_group_fraction': dead_groups / float(max(total_groups, 1)),
    }


def backward_mask_group(
    model: torch.nn.Module,
    batch: GRPOWindowBatch,
    *,
    p_start: int,
    p_end: int,
    d_const_tokens: float,
    tis_cap: float = 2.0,
    beta_kl: float = 0.0,
    microbatch_draws: int = 4,
    pad_token_id: int,
    skip_zero_advantage: bool = True,
) -> dict[str, Any]:
    """Run forward + backward for one prompt mask group ``[p_start, p_end)`` using One-Sided TIS-CISPO."""
    if d_const_tokens <= 0.0:
        raise ValueError(f'd_const_tokens must be positive, got {d_const_tokens}')
    if microbatch_draws < 1:
        raise ValueError(f'microbatch_draws must be >= 1, got {microbatch_draws}')
    device = next(model.parameters()).device

    items: list[tuple[list[int], list[int], float, list[float]]] = []
    for p_idx in range(int(p_start), int(p_end)):
        prompt = batch.prompt_token_ids[p_idx]
        for d_offset in range(8):
            flat_idx = p_idx * 8 + d_offset
            adv = float(batch.advantages[flat_idx])
            if skip_zero_advantage and adv == 0.0:
                continue
            items.append((
                prompt,
                batch.completion_token_ids[flat_idx],
                adv,
                batch.ref_log_probs[flat_idx],
            ))

    pg_loss_val = 0.0
    tis_sum = 0.0
    kl_sum = 0.0
    rho_values: list[float] = []
    upper_clip_tokens = 0
    low_rho_tokens = 0
    active_tokens = 0

    ordered = sorted(items, key=lambda x: len(x[0]) + len(x[1]))
    for start in range(0, len(ordered), int(microbatch_draws)):
        chunk = ordered[start:start + int(microbatch_draws)]
        pairs = [(p, c) for p, c, _, _ in chunk]
        ids, att, pos, spans = _right_pad_sequences(pairs, pad_token_id=pad_token_id, device=device)
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits
        lps = _gather_completion_log_probs(logits, pairs, spans, device=device)

        chunk_loss = torch.zeros((), dtype=torch.float32, device=device)
        for (_, _, adv, ref_vals), lp in zip(chunk, lps):
            ref_t = torch.tensor(ref_vals, dtype=torch.float32, device=device)
            log_ratio = (lp - ref_t).clamp(-30.0, 30.0)
            rho = torch.exp(log_ratio)
            w = torch.clamp(rho, max=float(tis_cap)).detach()
            chunk_loss = chunk_loss - (w * float(adv) * lp).sum() / float(d_const_tokens)

            with torch.no_grad():
                tis_sum += float((torch.clamp(rho, max=float(tis_cap)) * float(adv)).sum().item())
                kl_t = torch.exp(-log_ratio) + log_ratio - 1.0
                kl_sum += float(kl_t.sum().item())
                if float(beta_kl) > 0.0:
                    pass
                rho_cpu = rho.detach().cpu().tolist()
                rho_values.extend(float(x) for x in rho_cpu)
                upper_clip_tokens += int((rho > float(tis_cap)).sum().item())
                low_rho_tokens += int((rho < 0.1).sum().item())
                active_tokens += int(lp.numel())

            if float(beta_kl) > 0.0:
                kl_term = float(beta_kl) * (torch.exp(-log_ratio) + log_ratio - 1.0).sum() / float(d_const_tokens)
                chunk_loss = chunk_loss + kl_term

        if not bool(torch.isfinite(chunk_loss).item()):
            raise ValueError('nonfinite GRPO policy loss')
        pg_loss_val += float(chunk_loss.detach().item())
        chunk_loss.backward()
        del logits, lps, chunk_loss

    return {
        'pg_loss': pg_loss_val,
        'tis_sum': tis_sum,
        'kl_sum': kl_sum,
        'rho_values': rho_values,
        'upper_clip_tokens': upper_clip_tokens,
        'low_rho_tokens': low_rho_tokens,
        'active_tokens': active_tokens,
        'active_draws': len(items),
    }


def train_rewire_grpo(
    model: torch.nn.Module,
    window_source: GRPOWindowSource,
    out_dir: str | Path,
    *,
    plan: Mapping[str, Any],
    d_const_tokens: float,
    sink: Callable[[int, torch.nn.Module], None] | None = None,
    tis_cap: float | None = None,
    beta_kl: float | None = None,
    microbatch_draws: int | None = None,
    pad_token_id: int,
    model_context_limit: int,
    expected_base_sha256: str | None = None,
    execution_kind: str = 'real-cuda',
    gradient_checkpointing: bool = True,
    max_survivor_records: int | None = 10_000,
    val_fn: Callable[[torch.nn.Module, int], Mapping[str, Any]] | None = None,
    after_step: Callable[[int, Mapping[str, Any]], None] | None = None,
    skip_zero_advantage: bool = True,
) -> dict[str, Any]:
    """Run the One-Sided TIS-CISPO Hard-Concrete sparse-rewiring loop and write sealed logs/snapshots."""
    resolved_rank = int(plan['rank'])
    opt_cfg = plan['optimizer']
    resolved_read_lr = float(opt_cfg['reads']['lr'])
    betas = (float(opt_cfg['reads']['betas'][0]), float(opt_cfg['reads']['betas'][1]))
    eps = float(opt_cfg['reads']['eps'])
    weight_decay = float(opt_cfg['reads']['weight_decay'])
    max_grad_norm = float(opt_cfg['reads']['clip_norm'])
    mask_lr = float(opt_cfg['masks']['lr'])
    mask_betas = (float(opt_cfg['masks']['betas'][0]), float(opt_cfg['masks']['betas'][1]))
    mask_eps = float(opt_cfg['masks']['eps'])
    mask_wd = float(opt_cfg['masks']['weight_decay'])

    settings = plan['settings']
    tr = settings['training']
    warmup_steps = int(tr['warmup_steps'])
    freeze_step = int(tr['freeze_after_step']) if tr.get('freeze_after_step') is not None else None
    obj = settings['objective']
    l0_lambda = float(obj['l0_lambda'])
    resolved_tis_cap = float(obj.get('tis_cap', 2.0) if tis_cap is None else tis_cap)
    resolved_beta_kl = float(obj.get('beta_kl', 0.0) if beta_kl is None else beta_kl)

    hc_cfg = settings.get('hard_concrete', {})
    hc_beta = float(hc_cfg.get('beta', hc.BETA))
    hc_gamma = float(hc_cfg.get('gamma', hc.GAMMA))
    hc_zeta = float(hc_cfg.get('zeta', hc.ZETA))

    data_cfg = settings.get('data', {})
    mask_group_size = int(data_cfg.get('prompts_per_mask', hc.DEFAULT_GROUP_SIZE))
    resolved_mb_draws = int(data_cfg.get('microbatch_draws', 4) if microbatch_draws is None else microbatch_draws)
    mask_seed = int(settings['seeds']['mask_noise'])

    gc_rule = (settings.get('runtime') or {}).get('gradient_checkpointing')
    if gc_rule == 'non-reentrant' and not gradient_checkpointing and execution_kind != 'cpu-fixture':
        raise ValueError('plan requires runtime.gradient_checkpointing="non-reentrant"')

    plan_steps = list(plan['steps'])
    if not plan_steps:
        raise ValueError('plan steps must not be empty')
    if not all(p.dtype == torch.float32 for p in model.parameters()):
        raise ValueError('Every model and rewire weight must be FP32.')

    mods = rm.modules(model)
    if any(m.rank != resolved_rank for m in mods):
        raise ValueError(f'installed rewire rank does not match requested rank {resolved_rank}')
    rt._assert_step0_zero_coefficients(mods)

    base_before = sb.frozen_weight_hash(model, trained=rm.is_rewire_parameter)
    if execution_kind != 'cpu-fixture' and not expected_base_sha256:
        raise ValueError('expected_base_sha256 is required when execution_kind != "cpu-fixture"')
    if expected_base_sha256 is not None and base_before != expected_base_sha256:
        raise ValueError(f'Loaded frozen base hash {base_before} differs from expected {expected_base_sha256}.')

    device = next(model.parameters()).device
    if device.type == 'cuda' and not os.environ.get('CUBLAS_WORKSPACE_CONFIG'):
        raise ValueError('CUBLAS_WORKSPACE_CONFIG must be set before CUDA training for full determinism')
    torch.use_deterministic_algorithms(True)

    if gradient_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if hasattr(model, 'config') and hasattr(model.config, 'use_cache'):
        model.config.use_cache = False

    read_params, mask_params = rt.split_read_and_mask_parameters(model)
    total_steps = len(plan_steps)
    optimizer = torch.optim.AdamW(
        [
            {'params': read_params, 'lr': resolved_read_lr, 'betas': betas, 'eps': eps, 'weight_decay': weight_decay},
            {'params': mask_params, 'lr': mask_lr, 'betas': mask_betas, 'eps': mask_eps, 'weight_decay': mask_wd},
        ],
        foreach=False,
    )
    plan_mults = [float(s['lr_multiplier']) for s in plan_steps]
    lr_fn = lambda i: plan_mults[i] if i < len(plan_mults) else 0.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_fn, lr_fn])

    cache = hc.SharedMaskCache(
        seed=mask_seed,
        group_size=mask_group_size,
        device=device,
        beta=hc_beta,
        gamma=hc_gamma,
        zeta=hc_zeta,
    )
    rm.set_gate(model, cache.gate)
    layer_shapes = {m.layer: tuple(m.rewire_log_alpha.shape) for m in mods}

    out_path = Path(out_dir)
    steps_log_path = out_path / 'logs' / 'steps.jsonl'
    val_log_path = out_path / 'logs' / 'validation.jsonl'
    settle_log_path = out_path / 'logs' / 'settle.jsonl'
    ckpt_set = set(int(s) for s in plan['checkpoints'])
    val_steps_set = set(int(s) for s in plan.get('validation_steps', []))
    snap_steps_set = set(int(s) for s in plan.get('gate_snapshot_steps', []))
    settle_cfg = (plan.get('cadences') or {}).get('settle') or {}
    settle_start = int(settle_cfg.get('first', rd.SETTLE_START_STEP))
    settle_interval = int(settle_cfg.get('every', rd.SETTLE_INTERVAL))
    tracker = (
        rd.SettleTracker(
            start=settle_start,
            interval=settle_interval,
            freeze_step=freeze_step,
            beta=hc_beta,
            gamma=hc_gamma,
            zeta=hc_zeta,
        )
        if settle_start >= settle_interval and total_steps >= settle_start
        else None
    )
    sealed_files: list[str] = ['logs/steps.jsonl']

    def _log_val(step: int) -> dict[str, Any] | None:
        if val_fn is None:
            return None
        res = dict(val_fn(model, step))
        res['step'] = int(step)
        rd.append_jsonl(val_log_path, res)
        if 'logs/validation.jsonl' not in sealed_files:
            sealed_files.append('logs/validation.jsonl')
        return res

    def _on_checkpoint_step(step: int, *, frozen_flag: bool) -> None:
        if step in ckpt_set:
            if sb.frozen_weight_hash(model, trained=rm.is_rewire_parameter) != base_before:
                raise ValueError('Training modified a frozen base parameter.')
            gate_norms, up_norms = rt._layer_norms(mods, gamma=hc_gamma, zeta=hc_zeta)
            la_map = {m.layer: m.rewire_log_alpha for m in mods}
            surv = hc.export_survivors(
                la_map,
                frozen=frozen_flag,
                norms_gate_by_layer=gate_norms,
                norms_up_by_layer=up_norms,
                step=step,
                meta={'rank': resolved_rank},
                max_survivor_records=max_survivor_records,
                beta=hc_beta,
                gamma=hc_gamma,
                zeta=hc_zeta,
            )
            rel = f'masks/step-{step}/{step}.json'
            hc.seal_survivor_export(out_path / 'masks' / f'step-{step}', surv, filename=f'{step}.json')
            if rel not in sealed_files:
                sealed_files.append(rel)
        if sink is not None:
            sink(step, model)

    frozen = False
    gate_norms_0, up_norms_0 = rt._layer_norms(mods, gamma=hc_gamma, zeta=hc_zeta)
    la_map_0 = {m.layer: m.rewire_log_alpha for m in mods}
    row0 = rd.step_dynamics_row(
        step=0,
        log_alpha_by_layer=la_map_0,
        norms_gate_by_layer=gate_norms_0,
        norms_up_by_layer=up_norms_0,
        frozen=False,
        lr_reads=float(optimizer.param_groups[0]['lr']),
        lr_masks=float(optimizer.param_groups[1]['lr']),
        examples_seen=0,
        beta=hc_beta,
        gamma=hc_gamma,
        zeta=hc_zeta,
    )
    row0['mask_group_log'] = None
    rd.append_jsonl(steps_log_path, row0, strict_monotonic_step=True)
    if tracker is not None:
        tracker.observe(0, la_map_0)
    if 0 in snap_steps_set:
        rd.save_log_alpha_snapshot(out_path / 'masks' / 'trace' / '0.npz', la_map_0, step=0, gamma=hc_gamma, zeta=hc_zeta)
    if 0 in val_steps_set:
        _log_val(0)
    _on_checkpoint_step(0, frozen_flag=False)

    model.train()
    examples_seen = 0
    hardening_record: dict[str, Any] | None = None
    step_records: list[dict[str, Any]] = []

    for step_idx in range(1, total_steps + 1):
        pstep = plan_steps[step_idx - 1]
        expected_frozen = pstep['masks'] == 'frozen-binary'
        if frozen != expected_frozen:
            raise ValueError(f'step {step_idx}: frozen={frozen} disagrees with plan masks={pstep["masks"]!r}')
        expected_mult = float(pstep['lr_multiplier'])
        if abs(optimizer.param_groups[0]['lr'] - resolved_read_lr * expected_mult) > 1e-12 * max(1.0, resolved_read_lr):
            raise ValueError(f'step {step_idx}: read LR disagrees with plan lr_multiplier={expected_mult}')

        wb = window_source.get_window(step_idx, model, cache)
        if wb.prompt_ids != list(pstep['ids']):
            raise ValueError(f'step {step_idx}: prompt_ids {wb.prompt_ids} != plan {pstep["ids"]}')
        max_len = max(len(p) + len(c) for p, c in zip(
            [p for p in wb.prompt_token_ids for _ in range(8)],
            wb.completion_token_ids,
        ))
        if max_len > int(model_context_limit):
            raise ValueError(f'step {step_idx}: sequence length {max_len} exceeds model_context_limit {model_context_limit}')

        optimizer.zero_grad(set_to_none=True)
        boundaries = cache.begin_step(step_idx, len(wb.prompt_ids))
        if boundaries != [tuple(g) for g in pstep['mask_groups']] or boundaries != wb.mask_groups:
            raise ValueError(f'step {step_idx}: mask boundaries {boundaries} mismatch')

        pg_total = 0.0
        tis_sum_step = 0.0
        kl_sum_step = 0.0
        rho_all: list[float] = []
        upper_clip_step = 0
        low_rho_step = 0
        active_tokens_step = 0
        active_draws_step = 0

        for group_idx, (p_start, p_end) in enumerate(boundaries):
            if not frozen:
                if wb.pre_drawn_u is not None:
                    cache.set_group_u(wb.pre_drawn_u[group_idx])
                else:
                    cache.draw_group(layer_shapes, dtype=torch.float32)
            st = backward_mask_group(
                model,
                wb,
                p_start=p_start,
                p_end=p_end,
                d_const_tokens=float(d_const_tokens),
                tis_cap=resolved_tis_cap,
                beta_kl=resolved_beta_kl,
                microbatch_draws=resolved_mb_draws,
                pad_token_id=pad_token_id,
                skip_zero_advantage=skip_zero_advantage,
            )
            pg_total += st['pg_loss']
            tis_sum_step += st['tis_sum']
            kl_sum_step += st['kl_sum']
            rho_all.extend(st['rho_values'])
            upper_clip_step += st['upper_clip_tokens']
            low_rho_step += st['low_rho_tokens']
            active_tokens_step += st['active_tokens']
            active_draws_step += st['active_draws']
        cache.clear()

        l0_eff = l0_lambda if wb.active_group_fraction > 0.0 else 0.0
        if not frozen and float(l0_eff) > 0.0:
            exp_active_sum = sum(
                hc.expected_active(m.rewire_log_alpha, beta=hc_beta, gamma=hc_gamma, zeta=hc_zeta) for m in mods
            )
            l0_term = float(l0_eff) * exp_active_sum
            l0_val = float(l0_term.detach().item())
            l0_term.backward()
            del exp_active_sum, l0_term
        else:
            l0_val = 0.0

        active_params = read_params if frozen else (read_params + mask_params)
        active_grads = [p.grad for p in active_params if p.grad is not None]
        if active_draws_step > 0 or l0_eff > 0.0:
            if not active_grads or not all(torch.isfinite(g).all().item() for g in active_grads):
                raise ValueError(f'step {step_idx}: missing or nonfinite training gradients')

        grad_norm_reads = (
            float(torch.nn.utils.clip_grad_norm_(read_params, max_grad_norm, error_if_nonfinite=True))
            if any(p.grad is not None for p in read_params)
            else 0.0
        )
        grad_norm_masks = 0.0 if frozen else rt._unclipped_grad_norm(mask_params)

        lr_reads_now = float(optimizer.param_groups[0]['lr'])
        lr_masks_now = float(optimizer.param_groups[1]['lr'])
        optimizer.step()
        scheduler.step()

        if scheduler.last_epoch != step_idx or not all(torch.isfinite(p).all().item() for p in active_params):
            raise ValueError(f'step {step_idx}: optimizer/scheduler progress or parameter finiteness failed')

        examples_seen += len(wb.completion_token_ids)
        gate_norms, up_norms = rt._layer_norms(mods, gamma=hc_gamma, zeta=hc_zeta)
        la_map = {m.layer: m.rewire_log_alpha for m in mods}

        dyn_row = rd.step_dynamics_row(
            step=step_idx,
            log_alpha_by_layer=la_map,
            norms_gate_by_layer=gate_norms,
            norms_up_by_layer=up_norms,
            frozen=frozen,
            ce_loss=pg_total,
            l0_loss=l0_val,
            total_loss=pg_total + l0_val,
            lr_reads=lr_reads_now,
            lr_masks=lr_masks_now,
            grad_norm_reads=grad_norm_reads,
            grad_norm_masks=grad_norm_masks,
            examples_seen=examples_seen,
            beta=hc_beta,
            gamma=hc_gamma,
            zeta=hc_zeta,
        )
        rho_arr = np.asarray(rho_all, dtype=np.float64) if rho_all else np.asarray([], dtype=np.float64)
        dyn_row.update({
            'pg_loss': pg_total,
            'tis_surrogate': tis_sum_step / float(d_const_tokens),
            'kl_k3': kl_sum_step / float(d_const_tokens),
            'mean_rho': float(rho_arr.mean()) if rho_arr.size else 1.0,
            'p95_rho': float(np.percentile(rho_arr, 95)) if rho_arr.size else 1.0,
            'upper_clip_frac': upper_clip_step / float(max(active_tokens_step, 1)),
            'low_rho_frac': low_rho_step / float(max(active_tokens_step, 1)),
            'dead_group_fraction': wb.dead_group_fraction,
            'active_draws': active_draws_step,
            'active_tokens': active_tokens_step,
            'mask_group_log': cache.step_logs[-1],
        })
        rd.append_jsonl(steps_log_path, dyn_row, strict_monotonic_step=True)
        step_records.append(dyn_row)

        if tracker is not None:
            settle_rec = tracker.observe(step_idx, la_map)
            if settle_rec is not None:
                rd.append_jsonl(settle_log_path, settle_rec)
                if 'logs/settle.jsonl' not in sealed_files:
                    sealed_files.append('logs/settle.jsonl')

        if step_idx in snap_steps_set:
            rd.save_log_alpha_snapshot(
                out_path / 'masks' / 'trace' / f'{step_idx}.npz', la_map, step=step_idx, gamma=hc_gamma, zeta=hc_zeta
            )
        if step_idx in val_steps_set:
            _log_val(step_idx)

        _on_checkpoint_step(step_idx, frozen_flag=frozen)

        if freeze_step is not None and step_idx == int(freeze_step):
            pre_counts = hc.count_gates(la_map, frozen=False, beta=hc_beta, gamma=hc_gamma, zeta=hc_zeta)
            val_before = dict(val_fn(model, step_idx)) if val_fn is not None else None
            for m in mods:
                hc.freeze_log_alpha(m.rewire_log_alpha, gamma=hc_gamma, zeta=hc_zeta)
            cache.freeze()
            rm.set_gate(model, None)
            frozen = True
            post_counts = hc.count_gates(
                {m.layer: m.rewire_log_alpha for m in mods}, frozen=True, beta=hc_beta, gamma=hc_gamma, zeta=hc_zeta
            )
            val_after = dict(val_fn(model, step_idx)) if val_fn is not None else None
            hardening_record = {
                'freeze_step': int(freeze_step),
                'rule': 'z_det > 0 (log_alpha > -ln(11)) -> +20.0 (binary 1), else -20.0 (binary 0)',
                'pre_expected_active': pre_counts['total']['expected_active'],
                'pre_nonzero': pre_counts['total']['nonzero_z_det'],
                'post_binary': post_counts['total']['binary_survivors'],
                'val_tis_before': val_before.get('tis_surrogate') if val_before is not None else None,
                'val_tis_after': val_after.get('tis_surrogate') if val_after is not None else None,
            }
            (out_path / 'hardening.json').write_bytes(au._encode(hardening_record))
            if 'hardening.json' not in sealed_files:
                sealed_files.append('hardening.json')

        if after_step is not None:
            after_step(step_idx, dyn_row)

    base_after = sb.frozen_weight_hash(model, trained=rm.is_rewire_parameter)
    if base_after != base_before:
        raise ValueError('Training modified a frozen base parameter.')

    return {
        'successful_steps': total_steps,
        'examples_seen': examples_seen,
        'rank': resolved_rank,
        'frozen': frozen,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'base_sha256_before': base_before,
        'base_sha256_after': base_after,
        'checkpoint_steps': sorted(s for s in ckpt_set if s <= total_steps),
        'hardening': hardening_record,
        'mask_group_logs': cache.step_logs,
        'sealed_files': sealed_files,
        'final_step_record': step_records[-1],
    }
