"""Sparse rewiring on Offline GRPO: typed launch record, pool verification, and frozen per-arm plan.

Design & spec: ``.scratch/sparse-rewiring-offline-grpo/{design.md,spec.md}``.
Stays completely isolated from sealed Gold (``sparse_rewiring_plan``), ``k = 2``
(``sparse_rewiring_k2_plan``), and dense Offline GRPO (``offline_grpo_training``) modules.

Key contracts (signed 2026-12-05):
- OG-D1: One-Sided TIS-CISPO (``tis_cap = 2.0``, ``beta_kl = 0.0``) with precomputed frozen ``log_mu``.
- OG-D2: Headroom-scaled ``lambda_scaled = 6.0e-4 * (delta_j_offgrpo / 0.1777)`` from Stage 1 ``val128-grpo-pool``.
- OG-D3: Two-sided scout survival gate ``[4, 40]``: ``< 4`` triggers Run B1 (``lambda / 3``), ``> 40`` triggers Run B2 (``lambda * 3``).
- OG-D4: Rank 1 only (no Rank 0): scout ``seed 42`` first, then ``seed 43`` on validated ``lambda*``.
- OG-D5: Rank-1 ``read_lr = 1.5e-3``, ``mask_lr = 0.1``, ``clip_norm = 1.0``.
- OG-D6: Fixed pool-mean window token denominator ``D_const``, zero-advantage draw skipping, active-group gated L0.
- OG-D7: ``1,024`` steps (16 epochs × 64 windows), warmup ``20``, cosine to ``0``, freeze ``z_det > 0`` after step ``960``.
- OG-D8: ``prompts_per_mask = 4`` (2 mask draws/step), ``microbatch_draws = 4`` (gated by qualification parity).
- OG-D9: Export all Rank-1 artifacts to ``Prasadmahadik/spar-sparse-rewiring-artifacts``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pilot_eval import c_attribution_chain as cc
from pilot_eval import sparse_rewiring_k2_plan as k2p
from pilot_eval import sparse_rewiring_plan as sp
from pilot_eval.attribution_chain import LaunchRefused
from pilot_eval.training import file_hash
from pilot_eval.workflow import _hash

REPO = Path(__file__).resolve().parents[1]

LAUNCH_SCHEMA = 'sparse-rewiring-offgrpo/launch-record-v1'
LAUNCH_SCHEMA_V2 = 'sparse-rewiring-offgrpo/launch-record-v2'
PLAN_SCHEMA = 'sparse-rewiring-offgrpo/plan-v1'
PLAN_SCHEMA_V2 = 'sparse-rewiring-offgrpo/plan-v2'

VALID_LOSS_TYPES_V2 = ('one-sided-tis-cispo', 'forward-kl-distill')
VALID_KL_MODES_V2 = ('exact_reverse', 'exact_forward', 'exact_symmetric', 'k3_safe')
REQUIRED_DECISIONS_V2 = tuple(f'OG-D{i}' for i in range(1, 10)) + tuple(f'PC-D{i}' for i in range(1, 6))

GOLD_VAL_CE_HEADROOM = 0.5728 - 0.3951   # 0.1777 nats/token (Gold production report)
GOLD_MATCHED_LAMBDA = 6.0e-4
SURVIVOR_MIN = 4
SURVIVOR_MAX = 40
CONDITIONAL_LAMBDA_FACTOR = 3.0

DEFAULT_TIS_CAP = 2.0
DEFAULT_BETA_KL = 0.0
DEFAULT_R1_READ_LR = 1.5e-3
DEFAULT_EXPORT_REPO = 'Prasadmahadik/spar-sparse-rewiring-artifacts'
OFFLINE_GRPO_ADAPTER_WEIGHTS_SHA256 = '6601551812ab754ccf35c0fbd5f6cf181786636683e9367b24c4f92451a1c93f'

NUM, INT, TEXT = cc.NUM, cc.INT, cc.TEXT
SCHEMA = {
    'schema': TEXT, 'mode': TEXT, 'label': TEXT, 'code_commit': TEXT, 'executable_sha256': TEXT,
    'pod_id': TEXT, 'pod_stop_commands': [TEXT], 'volume_identity': TEXT, 'export_repo': TEXT,
    'hourly_cost_usd': cc.COST,
    'timeouts_seconds': {'copy': NUM, 'export_attempt': NUM, 'stop_attempt': NUM, 'writer_join': NUM},
    'marker_stale_seconds': NUM,
    'disk': {'min_free_gb': NUM, 'container_total_gb': NUM},
    'hardware': {'gpu': TEXT, 'count': INT},
    'arms': {'*': {'run_id': TEXT, 'rank': INT, 'read_lr': NUM, 'seed': INT}},
    'model': {'layers': INT, 'hidden': INT, 'intermediate': INT, 'parts': [TEXT], 'positions': TEXT},
    'data': {
        'recipe': TEXT, 'total_questions': INT, 'draws_per_question': INT,
        'steps_per_epoch': INT, 'prompts_per_step': INT, 'prompts_per_mask': INT,
        'microbatch_draws': INT, 'epoch1_order': TEXT, 'later_epochs': TEXT,
        'denominator': TEXT, 'zero_advantage_policy': TEXT,
    },
    'training': {'steps': INT, 'warmup_steps': INT, 'schedule': TEXT, 'freeze_after_step': INT, 'freeze_rule': TEXT},
    'objective': {
        'loss_type': TEXT, 'tis_cap': NUM, 'beta_kl': NUM, 'lambda_regime': TEXT,
        'l0_lambda': NUM, 'l0_term': TEXT,
        'survivor_min': INT, 'survivor_max': INT, 'conditional_lambda_factor': NUM,
    },
    'optimizer': {
        'name': TEXT, 'implementation': TEXT,
        'reads': {'betas': [NUM], 'eps': NUM, 'weight_decay': NUM, 'clip_norm': NUM},
        'masks': {'lr': NUM, 'betas': [NUM], 'eps': NUM, 'weight_decay': NUM, 'clip': TEXT},
    },
    'hard_concrete': {'beta': NUM, 'gamma': NUM, 'zeta': NUM, 'log_alpha_init': NUM, 'read_init': TEXT},
    'seeds': {'data_order_base': INT, 'mask_noise_offset': INT},
    'runtime': {
        'dtype': TEXT, 'precision': TEXT, 'attention': TEXT, 'kv_cache': TEXT,
        'gradient_checkpointing': TEXT, 'determinism': TEXT, 'cublas_workspace': TEXT,
    },
    'checkpoints': [INT],
    'cadences': {
        'step_metrics_every': INT, 'validation_ce_every': INT, 'gate_snapshot_every': INT,
        'settle': {'first': INT, 'every': INT, 'jaccard_min': NUM, 'expected_change_max': NUM},
    },
    'storage': {'checkpoint_contents': [TEXT], 'optimizer_state': TEXT, 'interruption': TEXT, 'gate_snapshot_dtype': TEXT},
    'evaluation': {
        'validation': {'questions': INT, 'targets': TEXT, 'generator_engine': TEXT, 'ce_masks': TEXT, 'greedy_at': TEXT},
        'cohort150': {'steps': [INT], 'role': TEXT},
        'cap': INT, 'eos_token_id': INT, 'repetition_penalty': NUM, 'scorer': TEXT, 'batch_size': INT,
    },
    'qualification': {
        'memory_fraction': NUM, 'disposable_steps': INT, 'greedy_questions': INT,
        'cached_vs_forced_rows': INT, 'cached_vs_forced_abs_max': NUM, 'recompute_rel_max': NUM,
        'step1_push_atol': NUM, 'step1_push_rtol': NUM,
    },
    'routing': {'gate_receipt': TEXT, 'headroom_summary': TEXT},
    'decisions': {'*': TEXT},
    'inputs': {
        'artifact_root': TEXT, 'bundle': TEXT, 'model_dir': TEXT, 'work_dir': TEXT,
        'offline_pool_dir': TEXT, 'offline_grpo_adapter': TEXT, 'val128_grpo_pool': TEXT,
    },
}

USER_FILLED = (
    'code_commit', 'executable_sha256', 'pod_id', 'objective.l0_lambda',
    'routing.gate_receipt', 'routing.headroom_summary',
    'inputs.artifact_root', 'inputs.bundle', 'inputs.model_dir', 'inputs.work_dir', 'inputs.val128_grpo_pool',
)
REQUIRED_DECISIONS = tuple(f'OG-D{i}' for i in range(1, 10))

SCHEMA_V2 = {
    **SCHEMA,
    'training': {
        **SCHEMA['training'],
        'mask_freeze_until_step': INT,
        'l0_ramp_steps': INT,
    },
    'objective': {
        **SCHEMA['objective'],
        'kl_mode': TEXT,
        'lambda_scale': NUM,
    },
    'circuit_breaker': {
        'min_step': INT,
        'min_mean_rho': NUM,
        'max_exact_kl': NUM,
        'greedy_probe_every': INT,
        'greedy_probe_questions': INT,
        'min_greedy_acc': NUM,
        'max_greedy_tokens': NUM,
    },
}
USER_FILLED_V2 = USER_FILLED + ('objective.beta_kl',)

RULES_V2 = {
    k: v for k, v in {
        'export_repo': DEFAULT_EXPORT_REPO,
        'model.layers': sp.LAYERS, 'model.hidden': sp.HIDDEN, 'model.intermediate': sp.INTERMEDIATE,
        'model.parts': ['gate', 'up'], 'model.positions': 'all-unpadded',
        'data.recipe': 'offline-grpo-pool', 'data.draws_per_question': 8,
        'data.epoch1_order': 'offline-grpo-v1-frozen-windows',
        'data.later_epochs': 'reshuffle-64-windows-per-epoch',
        'data.denominator': 'pool-mean-window-tokens',
        'data.zero_advantage_policy': 'skip-backward-identical',
        'training.schedule': 'linear-warmup-cosine-to-zero', 'training.freeze_rule': 'z_det>0',
        'objective.tis_cap': DEFAULT_TIS_CAP,
        'objective.l0_term': 'once-per-step-expected-active-gated',
        'objective.survivor_min': SURVIVOR_MIN,
        'objective.survivor_max': SURVIVOR_MAX,
        'objective.conditional_lambda_factor': CONDITIONAL_LAMBDA_FACTOR,
        'optimizer.name': 'adamw', 'optimizer.implementation': 'foreach-off', 'optimizer.masks.clip': 'none',
        'hard_concrete.read_init': 'a~N(0,1)/sqrt(d);b=0',
        'runtime.dtype': 'float32', 'runtime.precision': 'ieee', 'runtime.attention': 'eager',
        'runtime.kv_cache': 'off-in-training', 'runtime.gradient_checkpointing': 'non-reentrant',
        'runtime.determinism': 'full', 'runtime.cublas_workspace': ':4096:8',
        'storage.checkpoint_contents': ['read_factors', 'log_alpha', 'seal'],
        'storage.optimizer_state': 'none', 'storage.interruption': 'restart-from-step-0',
        'storage.gate_snapshot_dtype': 'float16',
        'evaluation.validation.targets': 'val128-grpo-pool',
        'evaluation.validation.ce_masks': 'deterministic',
        'evaluation.validation.greedy_at': 'checkpoints',
        'evaluation.repetition_penalty': 1.0, 'evaluation.scorer': 'flexible-v3',
    }.items()
}

RULES = {
    'export_repo': DEFAULT_EXPORT_REPO,
    'model.layers': sp.LAYERS, 'model.hidden': sp.HIDDEN, 'model.intermediate': sp.INTERMEDIATE,
    'model.parts': ['gate', 'up'], 'model.positions': 'all-unpadded',
    'data.recipe': 'offline-grpo-pool', 'data.draws_per_question': 8,
    'data.epoch1_order': 'offline-grpo-v1-frozen-windows',
    'data.later_epochs': 'reshuffle-64-windows-per-epoch',
    'data.denominator': 'pool-mean-window-tokens',
    'data.zero_advantage_policy': 'skip-backward-identical',
    'training.schedule': 'linear-warmup-cosine-to-zero', 'training.freeze_rule': 'z_det>0',
    'objective.loss_type': 'one-sided-tis-cispo',
    'objective.tis_cap': DEFAULT_TIS_CAP,
    'objective.beta_kl': DEFAULT_BETA_KL,
    'objective.l0_term': 'once-per-step-expected-active-gated',
    'objective.survivor_min': SURVIVOR_MIN,
    'objective.survivor_max': SURVIVOR_MAX,
    'objective.conditional_lambda_factor': CONDITIONAL_LAMBDA_FACTOR,
    'optimizer.name': 'adamw', 'optimizer.implementation': 'foreach-off', 'optimizer.masks.clip': 'none',
    'hard_concrete.read_init': 'a~N(0,1)/sqrt(d);b=0',
    'runtime.dtype': 'float32', 'runtime.precision': 'ieee', 'runtime.attention': 'eager',
    'runtime.kv_cache': 'off-in-training', 'runtime.gradient_checkpointing': 'non-reentrant',
    'runtime.determinism': 'full', 'runtime.cublas_workspace': ':4096:8',
    'storage.checkpoint_contents': ['read_factors', 'log_alpha', 'seal'],
    'storage.optimizer_state': 'none', 'storage.interruption': 'restart-from-step-0',
    'storage.gate_snapshot_dtype': 'float16',
    'evaluation.validation.targets': 'val128-grpo-pool',
    'evaluation.validation.ce_masks': 'deterministic',
    'evaluation.validation.greedy_at': 'checkpoints',
    'evaluation.repetition_penalty': 1.0, 'evaluation.scorer': 'flexible-v3',
}

PRODUCTION = {
    'hardware': {'gpu': 'A100-80GB', 'count': 1},
    'data.total_questions': 512, 'data.steps_per_epoch': 64,
    'data.prompts_per_step': 8, 'data.prompts_per_mask': 4,
    'training.steps': 1024, 'training.warmup_steps': 20, 'training.freeze_after_step': 960,
    'optimizer.reads.betas': [0.9, 0.99], 'optimizer.reads.eps': 1.0e-8,
    'optimizer.reads.weight_decay': 0.0, 'optimizer.reads.clip_norm': 1.0,
    'optimizer.masks.lr': 0.1, 'optimizer.masks.betas': [0.9, 0.99],
    'optimizer.masks.eps': 1.0e-8, 'optimizer.masks.weight_decay': 0.0,
    'hard_concrete.beta': 2.0 / 3.0, 'hard_concrete.gamma': -0.1,
    'hard_concrete.zeta': 1.1, 'hard_concrete.log_alpha_init': 1.0,
    'seeds.data_order_base': 42, 'seeds.mask_noise_offset': 1000,
    'checkpoints': [0, 8, 16, 32, 64, 128, 256, 512, 768, 960, 1024],
    'cadences.step_metrics_every': 1, 'cadences.validation_ce_every': 16, 'cadences.gate_snapshot_every': 16,
    'cadences.settle.first': 256, 'cadences.settle.every': 64,
    'cadences.settle.jaccard_min': 0.99, 'cadences.settle.expected_change_max': 0.02,
    'evaluation.validation.questions': 128,
    'evaluation.validation.generator_engine': 'hf-fp32-ieee',
    'evaluation.cohort150.steps': [1024], 'evaluation.cohort150.role': 'evaluation-only',
    'evaluation.cap': 1024, 'evaluation.eos_token_id': 151645, 'evaluation.batch_size': 16,
}


# --- calibration & two-sided scout gate (OG-D2, OG-D3) ---------------------------------------------

def compute_offgrpo_scaled_lambda(
    j_untuned: float,
    j_dense: float,
    *,
    base_lambda: float = GOLD_MATCHED_LAMBDA,
    gold_headroom: float = GOLD_VAL_CE_HEADROOM,
) -> dict[str, float]:
    """Compute headroom-scaled lambda from Stage-1 val128-grpo-pool TIS surrogate headroom."""
    ju = float(j_untuned)
    jd = float(j_dense)
    if not (math.isfinite(ju) and math.isfinite(jd)):
        raise ValueError(f'non-finite TIS surrogate scores: untuned={j_untuned!r}, dense={j_dense!r}')
    delta_j = jd - ju
    if delta_j <= 0.0:
        raise ValueError(f'non-positive Offline GRPO TIS headroom: untuned={ju}, dense={jd}')
    ratio = delta_j / float(gold_headroom)
    return {
        'j_untuned': ju,
        'j_dense': jd,
        'delta_j_offgrpo': delta_j,
        'gold_headroom': float(gold_headroom),
        'headroom_ratio': ratio,
        'lambda_matched_ref': float(base_lambda),
        'lambda_scaled': float(base_lambda) * ratio,
    }


def classify_scout_gate(
    survivor_count: int,
    *,
    current_lambda: float,
    min_survivors: int = SURVIVOR_MIN,
    max_survivors: int = SURVIVOR_MAX,
    factor: float = CONDITIONAL_LAMBDA_FACTOR,
) -> dict[str, Any]:
    """OG-D3 two-sided scout survival gate: [4, 40] passes to s43; <4 -> lambda/3; >40 -> lambda*3."""
    if type(survivor_count) is not int or survivor_count < 0:
        raise ValueError(f'survivor_count must be a non-negative integer, got {survivor_count!r}')
    lam = float(current_lambda)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError(f'current_lambda must be positive finite, got {current_lambda!r}')
    fac = float(factor)
    if not math.isfinite(fac) or fac <= 1.0:
        raise ValueError(f'factor must be > 1.0, got {factor!r}')
    if survivor_count < int(min_survivors):
        return {
            'decision': 'trigger-run-b1-lower',
            'authorized_stage3': False,
            'next_lambda_regime': 'run-b1-lower',
            'next_lambda': lam / fac,
            'survivor_count': survivor_count,
            'min_survivors': int(min_survivors),
            'max_survivors': int(max_survivors),
        }
    if survivor_count > int(max_survivors):
        return {
            'decision': 'trigger-run-b2-higher',
            'authorized_stage3': False,
            'next_lambda_regime': 'run-b2-higher',
            'next_lambda': lam * fac,
            'survivor_count': survivor_count,
            'min_survivors': int(min_survivors),
            'max_survivors': int(max_survivors),
        }
    return {
        'decision': 'pass',
        'authorized_stage3': True,
        'next_lambda_regime': None,
        'next_lambda': lam,
        'survivor_count': survivor_count,
        'min_survivors': int(min_survivors),
        'max_survivors': int(max_survivors),
    }


# --- launch record validation & sealing --------------------------------------------------------------

def _is_v2_record(record: Mapping[str, Any]) -> bool:
    return record.get('schema') == LAUNCH_SCHEMA_V2


def phase_c_mask_lr_multiplier(step: int, *, mask_freeze_until: int, freeze_after: int) -> float:
    """Two-phase mask LR multiplier: 0 during Phase 1 read warmup, smooth warmup+cosine during Phase 2, 0 after freeze."""
    if step <= mask_freeze_until or step > freeze_after:
        return 0.0
    span = max(int(freeze_after) - int(mask_freeze_until), 1)
    rel = int(step) - int(mask_freeze_until)
    mw = min(16, max(1, span // 8))
    if rel <= mw:
        return float(rel) / float(mw)
    if span <= mw:
        return 1.0
    progress = float(rel - mw) / float(span - mw)
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def phase_c_l0_multiplier(step: int, *, mask_freeze_until: int, l0_ramp_steps: int, freeze_after: int) -> float:
    """Two-phase L0 multiplier: 0 during Phase 1 read warmup, linear ramp over l0_ramp_steps, 1.0 until freeze, 0 after."""
    if step <= mask_freeze_until or step > freeze_after:
        return 0.0
    if l0_ramp_steps <= 0:
        return 1.0
    rel = int(step) - int(mask_freeze_until)
    return min(1.0, float(rel) / float(l0_ramp_steps))


def _check_arms(record: dict[str, Any]) -> None:
    arms = record['arms']
    is_v2 = _is_v2_record(record)
    if not arms:
        raise LaunchRefused('arms must be non-empty')
    seen_run_ids, seen_seeds = set(), set()
    for name, arm in arms.items():
        if arm['rank'] != 1:
            raise LaunchRefused(f'{name}: OG-D4 fixes rank == 1 only, got {arm["rank"]}')
        if not arm['read_lr'] > 0:
            raise LaunchRefused(f'{name}.read_lr must be positive')
        if record['mode'] == 'production':
            if is_v2:
                max_read_lr = 3.0e-3 if (record.get('objective') or {}).get('loss_type') == 'forward-kl-distill' else 2.0e-3
                if not (0.0 < float(arm['read_lr']) <= max_read_lr):
                    raise LaunchRefused(f'{name}: Phase C production Rank 1 read_lr must be in (0, {max_read_lr:g}], got {arm["read_lr"]}')
            elif not sp._same(arm['read_lr'], DEFAULT_R1_READ_LR):
                raise LaunchRefused(f'{name}: production Rank 1 read_lr must be {DEFAULT_R1_READ_LR} (OG-D5)')
        if not str(arm['run_id']).replace('-', '').isalnum():
            raise LaunchRefused(f"run_id {arm['run_id']!r} must be alphanumeric/hyphen")
        if arm['run_id'] in seen_run_ids:
            raise LaunchRefused('each arm needs its own run_id')
        seen_run_ids.add(arm['run_id'])
        if arm['seed'] in seen_seeds:
            raise LaunchRefused('each arm needs its own distinct seed')
        seen_seeds.add(arm['seed'])
    if record['mode'] == 'production' and sorted(seen_seeds) != [42, 43]:
        raise LaunchRefused(f'production OG-D4 requires exact two-seed set [42, 43], got {sorted(seen_seeds)}')


def _check_shape(record: dict[str, Any]) -> None:
    data, training, cad = record['data'], record['training'], record['cadences']
    steps, warmup, freeze = training['steps'], training['warmup_steps'], training['freeze_after_step']
    if not 0 < warmup < freeze < steps:
        raise LaunchRefused('need 0 < warmup_steps < freeze_after_step < steps')
    if data['total_questions'] != data['steps_per_epoch'] * data['prompts_per_step']:
        raise LaunchRefused('data.total_questions must equal steps_per_epoch * prompts_per_step')
    if data['prompts_per_mask'] < 1 or data['prompts_per_step'] % data['prompts_per_mask'] != 0:
        raise LaunchRefused('data.prompts_per_mask must divide prompts_per_step')
    if data['microbatch_draws'] not in (1, 2, 4, 8):
        raise LaunchRefused('data.microbatch_draws must be in {1, 2, 4, 8}')
    points = record['checkpoints']
    if points != sorted(set(points)) or points[0] != 0 or points[-1] != steps or freeze not in points:
        raise LaunchRefused('checkpoints must be increasing, start at 0, end at steps and include freeze')
    for step in record['evaluation']['cohort150']['steps']:
        if step not in points:
            raise LaunchRefused(f'cohort150 step {step} is not a checkpoint')
    for key in ('step_metrics_every', 'validation_ce_every', 'gate_snapshot_every'):
        if not 0 < cad[key] <= steps:
            raise LaunchRefused(f'cadences.{key} must be in 1..steps')
    settle = cad['settle']
    if not (0 < settle['every'] and 0 < settle['first'] <= freeze and 0 < settle['jaccard_min'] <= 1
            and settle['expected_change_max'] > 0):
        raise LaunchRefused('cadences.settle is inconsistent with freeze or out of range')
    groups = record['optimizer']
    for part in ('reads', 'masks'):
        if len(groups[part]['betas']) != 2 or not all(0 <= b < 1 for b in groups[part]['betas']):
            raise LaunchRefused(f'optimizer.{part}.betas must be two numbers in [0, 1)')
    if groups['reads']['clip_norm'] <= 0:
        raise LaunchRefused('optimizer.reads.clip_norm must be positive')
    hc = record['hard_concrete']
    if not (hc['gamma'] < 0 < 1 < hc['zeta'] and hc['beta'] > 0):
        raise LaunchRefused('hard concrete needs gamma < 0, zeta > 1, beta > 0')
    q = record['qualification']
    if not 0 < q['memory_fraction'] <= 1:
        raise LaunchRefused('qualification.memory_fraction must be in (0, 1]')
    if not 0 < q['disposable_steps'] <= min(steps, data['steps_per_epoch']):
        raise LaunchRefused('qualification.disposable_steps must be in 1..steps_per_epoch')
    if not 1 <= q['greedy_questions'] <= record['evaluation']['validation']['questions']:
        raise LaunchRefused('qualification.greedy_questions must be in 1..evaluation.validation.questions')
    if (q['cached_vs_forced_rows'] < 1 or q['cached_vs_forced_abs_max'] <= 0
            or q['recompute_rel_max'] < 0 or q['step1_push_atol'] <= 0 or q['step1_push_rtol'] <= 0):
        raise LaunchRefused('qualification tolerances out of range')


def validate(
    record: dict[str, Any],
    *,
    code_commit: str,
    executable_sha256: str | None = None,
) -> dict[str, Any]:
    is_v2 = _is_v2_record(record)
    schema = SCHEMA_V2 if is_v2 else SCHEMA
    problems = cc.typecheck(record, schema)
    if problems:
        raise LaunchRefused(f'offgrpo launch record problems: {problems[:10]}')
    if record['schema'] not in (LAUNCH_SCHEMA, LAUNCH_SCHEMA_V2):
        raise LaunchRefused('not a sparse-rewiring-offgrpo launch record')
    if record['code_commit'] != code_commit:
        raise LaunchRefused(f"code commit {code_commit} differs from record's {record['code_commit']}")
    expected_exec_sha = executable_sha256 if executable_sha256 is not None else k2p.executable_code_sha256()
    if record['executable_sha256'] != expected_exec_sha:
        raise LaunchRefused(
            f"executable_sha256 {expected_exec_sha} differs from record's {record['executable_sha256']}; "
            'executable sources changed since sealing'
        )
    mode = record['mode']
    if mode not in ('rehearsal', 'production'):
        raise LaunchRefused('mode must be production or rehearsal')
    if mode == 'rehearsal' and not record['label'].startswith('rehearsal'):
        raise LaunchRefused('a rehearsal needs a label starting with "rehearsal"')
    if mode == 'production' and not record['label'].startswith('production'):
        raise LaunchRefused('a production record needs a label starting with "production"')
    rules = RULES_V2 if is_v2 else RULES
    for dotted, expected in rules.items():
        if not sp._same(sp._get(record, dotted), expected):
            raise LaunchRefused(f'{dotted} must be {expected!r} (spec; fixed in every mode)')

    obj = record['objective']
    if is_v2:
        if obj['loss_type'] not in VALID_LOSS_TYPES_V2:
            raise LaunchRefused(f"v2 objective.loss_type must be in {VALID_LOSS_TYPES_V2}, got {obj['loss_type']!r}")
        if obj['kl_mode'] not in VALID_KL_MODES_V2:
            raise LaunchRefused(f"v2 objective.kl_mode must be in {VALID_KL_MODES_V2}, got {obj['kl_mode']!r}")
        if obj['loss_type'] == 'one-sided-tis-cispo' and float(obj['beta_kl']) <= 0.0:
            raise LaunchRefused('Phase C (v2) TIS-CISPO requires objective.beta_kl > 0.0 (refusing beta_kl=0 collapse)')
        if obj['loss_type'] == 'forward-kl-distill' and float(obj['beta_kl']) > 0.0:
            raise LaunchRefused('Phase C (v2) forward-kl-distill forbids objective.beta_kl > 0.0 (teacher KL and base KL must not be mixed)')
        if float(obj['beta_kl']) < 0.0:
            raise LaunchRefused('objective.beta_kl must be non-negative')
        if float(obj['lambda_scale']) <= 0.0:
            raise LaunchRefused('objective.lambda_scale must be positive')
        tr = record['training']
        mfu = int(tr['mask_freeze_until_step'])
        l0r = int(tr['l0_ramp_steps'])
        freeze = int(tr['freeze_after_step'])
        if not (0 <= mfu < freeze):
            raise LaunchRefused(f'need 0 <= training.mask_freeze_until_step ({mfu}) < freeze_after_step ({freeze})')
        if not (0 <= l0r <= freeze - mfu):
            raise LaunchRefused(f'need 0 <= training.l0_ramp_steps ({l0r}) <= freeze_after_step - mask_freeze_until_step ({freeze - mfu})')
        cb = record['circuit_breaker']
        if obj['loss_type'] == 'forward-kl-distill':
            if float(cb['min_mean_rho']) != 0.0 or float(cb['max_exact_kl']) != 0.0:
                raise LaunchRefused(
                    'Phase C (v2) forward-kl-distill requires circuit_breaker.min_mean_rho == 0.0 and '
                    'max_exact_kl == 0.0 (base-anchored rho/KL breakers do not apply to teacher distillation; guard via greedy probe)'
                )
        else:
            if not (0.5 <= float(cb['min_mean_rho']) < 1.0):
                raise LaunchRefused('circuit_breaker.min_mean_rho must be in [0.5, 1.0)')
            if not (0.0 < float(cb['max_exact_kl']) <= 1.0):
                raise LaunchRefused('circuit_breaker.max_exact_kl must be in (0, 1.0]')
        if int(cb['greedy_probe_every']) < 1 or not (1 <= int(cb['greedy_probe_questions']) <= record['evaluation']['validation']['questions']):
            raise LaunchRefused('circuit_breaker greedy probe cadence/questions out of range')
        if not (0.0 <= float(cb['min_greedy_acc']) <= 1.0) or float(cb['max_greedy_tokens']) <= 0.0:
            raise LaunchRefused('circuit_breaker greedy accuracy/token thresholds out of range')
        if mode == 'production':
            if record['hardware'] != {'gpu': 'A100-80GB', 'count': 1}:
                raise LaunchRefused('Phase C production requires 1x A100-80GB')
            if (record['data']['total_questions'], record['data']['steps_per_epoch'],
                    record['data']['prompts_per_step'], record['data']['prompts_per_mask']) != (512, 64, 8, 4):
                raise LaunchRefused('Phase C production requires 512 questions, 64 steps/epoch, 8 prompts/step, 4 prompts/mask')
            if not (128 <= int(tr['steps']) <= 512):
                raise LaunchRefused(f"Phase C production training.steps must be in 128..512 (2-8 epochs), got {tr['steps']}")
            max_mask_lr = 0.15 if obj['loss_type'] == 'forward-kl-distill' else 0.05
            if not (0.0 < float(record['optimizer']['masks']['lr']) <= max_mask_lr):
                raise LaunchRefused(f"Phase C production optimizer.masks.lr must be in (0, {max_mask_lr:g}], got {record['optimizer']['masks']['lr']}")
            if record['evaluation']['cohort150']['steps'] != [int(tr['steps'])]:
                raise LaunchRefused('Phase C production evaluation.cohort150.steps must match [training.steps]')
    elif mode == 'production':
        for dotted, expected in PRODUCTION.items():
            actual = sp._get(record, dotted)
            if not sp._same(actual, expected):
                raise LaunchRefused(f'production {dotted} must be {expected!r}, got {actual!r}')

    valid_regimes = ('scaled', 'run-b1-lower', 'run-b2-higher', 'distill-explicit') if is_v2 else ('scaled', 'run-b1-lower', 'run-b2-higher')
    if obj['lambda_regime'] not in valid_regimes:
        raise LaunchRefused(f'objective.lambda_regime must be one of {valid_regimes}')
    if obj['l0_lambda'] <= 0:
        raise LaunchRefused('objective.l0_lambda must be positive')
    routing = record['routing']
    if not routing['headroom_summary'] or routing['headroom_summary'] == 'none':
        raise LaunchRefused('routing.headroom_summary from Stage 1 is required')
    if obj['lambda_regime'] in ('run-b1-lower', 'run-b2-higher'):
        if not routing['gate_receipt'] or routing['gate_receipt'] == 'none':
            raise LaunchRefused(f'regime {obj["lambda_regime"]} requires routing.gate_receipt from verified scout')

    req_dec = REQUIRED_DECISIONS_V2 if is_v2 else REQUIRED_DECISIONS
    missing = [d for d in req_dec if d not in record['decisions']]
    if missing:
        raise LaunchRefused(f'decisions missing: {missing}')

    _check_arms(record)
    _check_shape(record)

    planned = sp.planned_disk_bytes(record) / 1e9
    if record['disk']['container_total_gb'] < planned + record['disk']['min_free_gb']:
        raise LaunchRefused(
            f'disk.container_total_gb {record["disk"]["container_total_gb"]} is below planned '
            f'{planned:.2f} GB plus min_free_gb {record["disk"]["min_free_gb"]}'
        )
    cc.stop_commands(record)
    return record


def load_launch_record(
    path: str | Path,
    *,
    code_commit: str,
    executable_sha256: str | None = None,
) -> dict[str, Any]:
    return cc.load_launch_record(
        path,
        code_commit=code_commit,
        validator=lambda r, *, code_commit: validate(r, code_commit=code_commit, executable_sha256=executable_sha256),
    )


def draft_problems(draft_path: str | Path) -> list[str]:
    import yaml
    record = yaml.safe_load(Path(draft_path).read_text(encoding='utf-8'))
    is_v2 = isinstance(record, Mapping) and _is_v2_record(record)
    schema = SCHEMA_V2 if is_v2 else SCHEMA
    filled = set(USER_FILLED_V2 if is_v2 else USER_FILLED)
    return [p for p in cc.typecheck(record, schema)
            if not (p.endswith('(unresolved: null)') and p.split(' ')[0] in filled)]


def finalize_draft(
    draft_path: str | Path,
    out_path: str | Path,
    *,
    code_commit: str,
    executable_sha256: str | None = None,
    pod_id: str | None = None,
    fill: dict[str, Any] | None = None,
) -> Path:
    import yaml

    exec_sha = executable_sha256 if executable_sha256 is not None else k2p.executable_code_sha256()
    merged_fill = dict(fill or {})
    merged_fill.setdefault('executable_sha256', exec_sha)

    raw_peek = yaml.safe_load(Path(draft_path).read_text(encoding='utf-8'))
    fillable = USER_FILLED_V2 if (isinstance(raw_peek, Mapping) and _is_v2_record(raw_peek)) else USER_FILLED

    numeric_lambda = merged_fill.pop('objective.l0_lambda', None)
    numeric_beta_kl = merged_fill.pop('objective.beta_kl', None)
    gate_receipt_override = merged_fill.pop('routing.gate_receipt', None)
    if numeric_lambda is not None or numeric_beta_kl is not None or gate_receipt_override is not None:
        raw = raw_peek
        if numeric_lambda is not None:
            obj = raw.get('objective') if isinstance(raw, dict) else None
            if not isinstance(obj, dict):
                raise LaunchRefused('draft missing objective mapping')
            if obj.get('l0_lambda') is not None and not sp._same(obj['l0_lambda'], float(numeric_lambda)):
                raise LaunchRefused(
                    f"draft already sets objective.l0_lambda={obj['l0_lambda']!r}; refusing overwrite with {numeric_lambda!r}"
                )
            obj['l0_lambda'] = float(numeric_lambda)
        if numeric_beta_kl is not None:
            obj = raw.get('objective') if isinstance(raw, dict) else None
            if not isinstance(obj, dict):
                raise LaunchRefused('draft missing objective mapping')
            if obj.get('beta_kl') is not None and not sp._same(obj['beta_kl'], float(numeric_beta_kl)):
                raise LaunchRefused(
                    f"draft already sets objective.beta_kl={obj['beta_kl']!r}; refusing overwrite with {numeric_beta_kl!r}"
                )
            obj['beta_kl'] = float(numeric_beta_kl)
        if gate_receipt_override is not None:
            routing = raw.get('routing') if isinstance(raw, dict) else None
            if not isinstance(routing, dict):
                raise LaunchRefused('draft missing routing mapping')
            if routing.get('gate_receipt') not in (None, 'none') and routing.get('gate_receipt') != gate_receipt_override:
                raise LaunchRefused(
                    f"draft already sets routing.gate_receipt={routing['gate_receipt']!r}"
                )
            routing['gate_receipt'] = str(gate_receipt_override)
        with tempfile.TemporaryDirectory() as td:
            tmp_draft = Path(td) / Path(draft_path).name
            tmp_draft.write_text(yaml.safe_dump(raw, sort_keys=False), encoding='utf-8')
            return cc.finalize_draft(
                tmp_draft, out_path, code_commit=code_commit, pod_id=pod_id, fill=merged_fill,
                validator=lambda r, *, code_commit: validate(r, code_commit=code_commit, executable_sha256=exec_sha),
                fillable=fillable,
            )

    return cc.finalize_draft(
        draft_path, out_path, code_commit=code_commit, pod_id=pod_id, fill=merged_fill,
        validator=lambda r, *, code_commit: validate(r, code_commit=code_commit, executable_sha256=exec_sha),
        fillable=fillable,
    )


# --- verified offline pool & 16-epoch window scheduling ----------------------------------------------

def load_verified_offline_pool(
    pool_dir: str | Path,
    *,
    expected_handoff_sha256: str | None = None,
    require_full_512: bool = True,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Load and verify a sealed ``offline-grpo-pool-handoff-v1`` directory (``handoff.json`` + ``windows.json``)."""
    pdir = Path(pool_dir)
    if not pdir.is_dir():
        raise LaunchRefused(f'offline pool directory does not exist: {pdir}')
    handoff_path = pdir / 'handoff.json'
    windows_path = pdir / 'windows.json'
    if not handoff_path.is_file() or not windows_path.is_file():
        raise LaunchRefused(f'{pdir}: expected handoff.json and windows.json')
    handoff_sha = file_hash(handoff_path)
    if expected_handoff_sha256 is not None and handoff_sha != expected_handoff_sha256:
        raise LaunchRefused(f'{handoff_path}: sha256 {handoff_sha} differs from expected {expected_handoff_sha256}')
    handoff = json.loads(handoff_path.read_text(encoding='utf-8'))
    if handoff.get('protocol') != 'offline-grpo-pool-handoff-v1':
        raise LaunchRefused(f'{handoff_path}: unexpected protocol {handoff.get("protocol")!r}')
    windows_sha = file_hash(windows_path)
    if handoff.get('windows_sha256') != windows_sha:
        raise LaunchRefused(f'{windows_path}: sha256 {windows_sha} differs from handoff windows_sha256')

    windows = json.loads(windows_path.read_text(encoding='utf-8'))
    if not isinstance(windows, list) or not windows:
        raise LaunchRefused(f'{windows_path}: expected non-empty list of windows')

    seen_qids: set[str] = set()
    seen_draw_ids: set[str] = set()
    window_token_totals: list[int] = []
    window_active_fracs: list[float] = []
    total_draws = 0

    for w_idx, win in enumerate(windows):
        if not isinstance(win, list) or not win:
            raise LaunchRefused(f'{windows_path}: window {w_idx} empty or malformed')
        w_tok = 0
        active_groups = 0
        for row in win:
            qid = row.get('id')
            prompt_ids = row.get('input_ids')
            draws = row.get('draws')
            if not isinstance(qid, str) or not qid or qid in seen_qids:
                raise LaunchRefused(f'{windows_path}: duplicate or invalid question id {qid!r}')
            seen_qids.add(qid)
            if not isinstance(prompt_ids, list) or not prompt_ids or any(type(t) is not int or t < 0 for t in prompt_ids):
                raise LaunchRefused(f'{windows_path}: question {qid} has invalid input_ids')
            if not isinstance(draws, list) or len(draws) != 8:
                raise LaunchRefused(f'{windows_path}: question {qid} requires exactly 8 draws')
            effective_rewards: list[float] = []
            for d_idx, draw in enumerate(draws):
                if draw.get('group_id') != qid or draw.get('draw_index') != d_idx:
                    raise LaunchRefused(f'{windows_path}: {qid} draw {d_idx} identity mismatch')
                did = draw.get('draw_id')
                if did != f'{qid}:draw:{d_idx}' or did in seen_draw_ids:
                    raise LaunchRefused(f'{windows_path}: duplicate or malformed draw_id {did!r}')
                seen_draw_ids.add(did)
                comp = draw.get('generated_token_ids')
                mask = draw.get('completion_mask')
                if (not isinstance(comp, list) or not comp or any(type(t) is not int or t < 0 for t in comp)
                        or mask != [1] * len(comp)):
                    raise LaunchRefused(f'{windows_path}: {did} invalid generated_token_ids or completion_mask')
                reward = draw.get('reward_v3')
                capped = draw.get('capped')
                if type(reward) is bool or reward not in (0, 1) or type(capped) is not bool:
                    raise LaunchRefused(f'{windows_path}: {did} invalid reward_v3/capped')
                effective_rewards.append(0.0 if capped else float(reward))
                w_tok += len(comp)
                total_draws += 1
            if len(set(effective_rewards)) > 1:
                active_groups += 1
        window_token_totals.append(w_tok)
        window_active_fracs.append(active_groups / len(win))

    if require_full_512:
        if len(windows) != 64 or len(seen_qids) != 512 or total_draws != 4096:
            raise LaunchRefused(
                f'{windows_path}: full pool requires 64 windows, 512 questions, 4096 draws; '
                f'got ({len(windows)}, {len(seen_qids)}, {total_draws})'
            )

    meta = {
        'handoff_sha256': handoff_sha,
        'windows_sha256': windows_sha,
        'num_windows': len(windows),
        'num_questions': len(seen_qids),
        'total_draws': total_draws,
        'd_const_tokens': float(sum(window_token_totals) / len(window_token_totals)),
        'mean_active_group_fraction': float(sum(window_active_fracs) / len(window_active_fracs)),
    }
    return windows, meta


def build_epoch_windows(
    epoch1_windows: Sequence[Sequence[str]],
    *,
    total_steps: int,
    data_order_base: int = 42,
) -> list[list[str]]:
    """Expand ``epoch1_windows`` into ``total_steps`` windows.

    Epoch 1 preserves the frozen Offline-GRPO window order; epochs ``e >= 2`` reshuffle all question IDs
    with ``random.Random(data_order_base + e - 1)`` and partition them into equal-sized windows.
    """
    if not epoch1_windows:
        raise ValueError('epoch1_windows must not be empty')
    prompts_per_window = len(epoch1_windows[0])
    if prompts_per_window <= 0 or any(len(w) != prompts_per_window for w in epoch1_windows):
        raise ValueError('all epoch1 windows must have the same positive size')
    flat_ids = [qid for w in epoch1_windows for qid in w]
    if len(set(flat_ids)) != len(flat_ids):
        raise ValueError('epoch1_windows contains duplicate question IDs')
    steps_per_epoch = len(epoch1_windows)
    order: list[list[str]] = [list(w) for w in epoch1_windows]
    epoch = 2
    while len(order) < int(total_steps):
        shuffled = list(flat_ids)
        random.Random(int(data_order_base) + epoch - 1).shuffle(shuffled)
        for offset in range(0, len(shuffled), prompts_per_window):
            order.append(shuffled[offset:offset + prompts_per_window])
        epoch += 1
    return order[:int(total_steps)]


def plan_from_pool(
    record: dict[str, Any],
    arm: str,
    pool_windows: Sequence[Sequence[Mapping[str, Any]]],
    *,
    pool_meta: Mapping[str, Any],
    extra_inputs_sha256: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a frozen per-arm Offline-GRPO plan compatible with ``rewire_checkpoint`` and ``rewire_grpo_training``."""
    if arm not in record['arms']:
        raise ValueError(f'unknown arm {arm}')
    data, training = record['data'], record['training']
    epoch1_ids = [[str(q['id']) for q in win] for win in pool_windows]
    if len(epoch1_ids) != data['steps_per_epoch']:
        raise ValueError(f'pool has {len(epoch1_ids)} windows; record says steps_per_epoch={data["steps_per_epoch"]}')
    if any(len(w) != data['prompts_per_step'] for w in epoch1_ids):
        raise ValueError(f'every pool window must have prompts_per_step={data["prompts_per_step"]} questions')

    arm_record = record['arms'][arm]
    arm_seed = int(arm_record['seed'])
    total, warmup, freeze = int(training['steps']), int(training['warmup_steps']), int(training['freeze_after_step'])
    epoch_steps = int(data['steps_per_epoch'])
    d_const = float(pool_meta['d_const_tokens'])

    is_v2 = _is_v2_record(record)
    order = build_epoch_windows(epoch1_ids, total_steps=total, data_order_base=int(record['seeds']['data_order_base']))
    if is_v2:
        mfu = int(training['mask_freeze_until_step'])
        l0r = int(training['l0_ramp_steps'])
        steps = [
            dict(
                step=s,
                epoch=(s - 1) // epoch_steps + 1,
                ids=ids,
                batch_size=len(ids),
                mask_groups=sp._groups(len(ids), int(data['prompts_per_mask'])),
                lr_multiplier=sp.lr_multiplier(s, warmup=warmup, total=total),
                mask_lr_multiplier=phase_c_mask_lr_multiplier(s, mask_freeze_until=mfu, freeze_after=freeze),
                l0_multiplier=phase_c_l0_multiplier(s, mask_freeze_until=mfu, l0_ramp_steps=l0r, freeze_after=freeze),
                masks='warmup-fixed' if s <= mfu else ('trainable' if s <= freeze else 'frozen-binary'),
            )
            for s, ids in enumerate(order, 1)
        ]
    else:
        steps = [
            dict(
                step=s,
                epoch=(s - 1) // epoch_steps + 1,
                ids=ids,
                batch_size=len(ids),
                mask_groups=sp._groups(len(ids), int(data['prompts_per_mask'])),
                lr_multiplier=sp.lr_multiplier(s, warmup=warmup, total=total),
                masks='trainable' if s <= freeze else 'frozen-binary',
            )
            for s, ids in enumerate(order, 1)
        ]

    arm_seeds = dict(
        data_order_base=int(record['seeds']['data_order_base']),
        read_init_base=arm_seed,
        mask_noise=arm_seed + int(record['seeds']['mask_noise_offset']),
    )
    settings_keys = ('model', 'data', 'training', 'objective', 'hard_concrete', 'runtime', 'storage', 'evaluation', 'decisions')
    if is_v2:
        settings_keys = settings_keys + ('circuit_breaker',)
    settings = {k: record[k] for k in settings_keys}
    settings['seeds'] = arm_seeds

    inputs_payload: dict[str, Any] = {
        'handoff_sha256': pool_meta['handoff_sha256'],
        'windows_sha256': pool_meta['windows_sha256'],
        'epoch1_window_ids': epoch1_ids,
        'd_const_tokens': d_const,
    }
    if extra_inputs_sha256:
        inputs_payload.update(dict(extra_inputs_sha256))

    plan = dict(
        schema=PLAN_SCHEMA_V2 if is_v2 else PLAN_SCHEMA,
        arm=arm,
        run_id=arm_record['run_id'],
        rank=arm_record['rank'],
        read_lr=arm_record['read_lr'],
        seed=arm_seed,
        launch_run_sha256=cc.run_sha256(record),
        executable_sha256=record['executable_sha256'],
        d_const_tokens=d_const,
        settings=settings,
        optimizer=dict(record['optimizer'], reads=dict(record['optimizer']['reads'], lr=arm_record['read_lr'])),
        read_init_seeds=[arm_seed + layer for layer in range(record['model']['layers'])],
        trainable_parameters=dict(
            reads=sp.read_parameters(
                arm_record['rank'],
                layers=record['model']['layers'],
                hidden=record['model']['hidden'],
                intermediate=record['model']['intermediate'],
            ),
            log_alpha=record['model']['layers'] * record['model']['intermediate'],
        ),
        checkpoints=list(record['checkpoints']),
        checkpoint_bytes=sp.checkpoint_bytes(
            arm_record['rank'],
            layers=record['model']['layers'],
            hidden=record['model']['hidden'],
            intermediate=record['model']['intermediate'],
        ),
        validation_steps=sp.validation_steps(record),
        gate_snapshot_steps=sp.gate_snapshot_steps(record),
        settle_steps=sp.settle_steps(record),
        cohort150_steps=list(record['evaluation']['cohort150']['steps']),
        inputs=inputs_payload,
        steps=steps,
    )
    plan['plan_sha256'] = sp.plan_sha256(plan)
    return plan


# --- CLI ---------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m pilot_eval.sparse_rewiring_offgrpo_plan')
    sub = parser.add_subparsers(dest='command', required=True)

    check = sub.add_parser('check', help='list unresolved or mistyped leaves of a YAML draft')
    check.add_argument('draft')

    cal = sub.add_parser('calibrate-lambda', help='compute headroom-scaled lambda from Stage 1 val128-grpo-pool')
    cal.add_argument('--j-untuned', type=float, required=True)
    cal.add_argument('--j-dense', type=float, required=True)

    gate = sub.add_parser('classify-gate', help='evaluate OG-D3 two-sided scout gate [4, 40]')
    gate.add_argument('--survivors', type=int, required=True)
    gate.add_argument('--current-lambda', type=float, required=True)

    args = parser.parse_args(argv)
    if args.command == 'check':
        problems = draft_problems(args.draft)
        print('\n'.join(problems) if problems else 'no problems')
        return 1 if problems else 0
    if args.command == 'calibrate-lambda':
        print(json.dumps(compute_offgrpo_scaled_lambda(args.j_untuned, args.j_dense), indent=2))
        return 0
    print(json.dumps(classify_scout_gate(args.survivors, current_lambda=args.current_lambda), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
