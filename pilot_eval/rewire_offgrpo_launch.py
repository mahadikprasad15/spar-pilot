"""Stage-1 headroom calibration, qualification, two-sided gate routing, and chain launcher for Offline GRPO sparse rewiring.

Design & spec: ``.scratch/sparse-rewiring-offline-grpo/{design.md,spec.md}``.
Keeps full isolation from sealed Gold (``rewire_launch``) and k = 2 (``rewire_k2_launch``).
All volume/clean-restore file copies use ``shutil.copyfile`` or ``read_bytes/write_bytes``
(never ``shutil.copy2`` / ``os.utime`` metadata calls that fail on ``sl-0``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from pilot_eval import attribution_chain as pc
from pilot_eval import attribution_units as au
from pilot_eval import c_attribution_bundle as cb
from pilot_eval import c_attribution_chain as cc
from pilot_eval import hard_concrete as hc
from pilot_eval import rewire_bundle as rb
from pilot_eval import rewire_chain as rc
from pilot_eval import rewire_checkpoint as rckpt
from pilot_eval import rewire_evaluation as reval
from pilot_eval import rewire_grpo_training as rgrpo
from pilot_eval import rewire_launch as rl
from pilot_eval import rewire_module as rm
from pilot_eval import sft_backend as sb
from pilot_eval import sparse_rewiring_k2_plan as k2p
from pilot_eval import sparse_rewiring_offgrpo_plan as ogp
from pilot_eval import sparse_rewiring_plan as sp
from pilot_eval.attribution_chain import LaunchRefused, ResumeRefused
from pilot_eval.neuron_audit_collector import set_ieee_precision
from pilot_eval.training import file_hash
from pilot_eval.workflow import _hash
from scripts import generate_val128_grpo_pool as gen_pool

REPO = Path(__file__).resolve().parents[1]

HEADROOM_SCHEMA = 'spar.offline_grpo.headroom.v1'
GATE_RECEIPT_SCHEMA = 'spar.offline_grpo.gate_receipt.v1'

ARM_ALIASES: dict[str, str] = {
    's42': 'scout_r1_s42',
    'scout': 'scout_r1_s42',
    'scout_r1_s42': 'scout_r1_s42',
    's43': 'r1_s43',
    'r1_s43': 'r1_s43',
    'b1': 'r1_s42_b1',
    'run_b1': 'r1_s42_b1',
    'r1_s42_b1': 'r1_s42_b1',
    'b2': 'r1_s42_b2',
    'run_b2': 'r1_s42_b2',
    'r1_s42_b2': 'r1_s42_b2',
}


def references_dir(root: str | Path) -> Path:
    """Return the sealed Stage-1 references directory under ``root``."""
    return Path(root) / rc.REFERENCES_DIR


def _arm_dir(root: str | Path, arm: str) -> Path:
    return Path(root) / rc.REWIRE_SUBTREE / 'arms' / arm


def _canonical_sha256(obj: Any) -> str:
    return gen_pool.canonical_json_sha256(obj)


def _current_git_commit() -> str:
    return str(k2p.verified_code_identity(require_clean=False)['code_commit'])


def _sealed_copyfile_tree(src_dir: str | Path, dst_dir: str | Path) -> None:
    """Copy a directory tree strictly using ``shutil.copyfile`` (no ``utime``/``chmod`` calls)."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    for path in sorted(src.rglob('*')):
        if path.is_file():
            rel = path.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def base_hash_once_dir(model_dir: str | Path) -> str:
    """Compute a deterministic content hash over all regular files in a checkpoint directory (for non-base adapters)."""
    mdir = Path(model_dir)
    if not mdir.is_dir():
        raise LaunchRefused(f'checkpoint directory does not exist: {mdir}')
    manifest = {
        str(p.relative_to(mdir)): file_hash(p)
        for p in sorted(mdir.rglob('*'))
        if p.is_file()
    }
    return _canonical_sha256(manifest)


def frozen_base_hash_once(
    backend: Any = None,
    *,
    model_dir: str | Path,
    verify_bundle: bool = True,
) -> Callable[[], str]:
    """Return a cached callable yielding ``sft_backend.frozen_weight_hash`` for the pinned base model."""
    if verify_bundle and backend is not None and hasattr(backend, 'bundle'):
        return rl.base_hash_once(backend)

    cache: dict[str, str] = {}

    def _compute() -> str:
        if 'sha' not in cache:
            from transformers import AutoModelForCausalLM

            mdl = AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                local_files_only=True,
                torch_dtype=torch.float32,
                attn_implementation='eager',
            )
            cache['sha'] = sb.frozen_weight_hash(mdl, trained=rm.is_rewire_parameter)
        return cache['sha']

    return _compute


def _load_bundle_for_record(record: Mapping[str, Any]) -> dict[str, Any]:
    inputs = record['inputs']
    root = Path(inputs['artifact_root'])
    bundle_path = Path(inputs['bundle'])
    if not bundle_path.is_file():
        raise LaunchRefused(f'bundle file does not exist: {bundle_path}')
    bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
    if record['mode'] == 'production':
        cb.verify(root, bundle)
        return bundle
    for entry in bundle.get('files', []):
        fpath = root / entry['path']
        if not fpath.is_file():
            raise LaunchRefused(f'bundle entry missing: {fpath}')
        actual = file_hash(fpath)
        if actual != entry['sha256']:
            raise LaunchRefused(f'bundle file {fpath} sha256 {actual} != {entry["sha256"]}')
    return bundle


# --- val128-grpo-pool & Stage 1 TIS headroom ---------------------------------------------------------

def load_val128_grpo_pool(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_ids: Sequence[str] | None = None,
    expected_prompt_ids: Mapping[str, Sequence[int]] | None = None,
    require_qualified_recipe: bool = True,
    require_prod_recipe: bool = False,
) -> dict[str, Any]:
    """Load and cryptographically verify a sealed ``val128_grpo_pool.json`` file."""
    pool_path = Path(path)
    if not pool_path.is_file():
        raise LaunchRefused(f'val128_grpo_pool does not exist: {pool_path}')
    actual_file_sha = file_hash(pool_path)
    if expected_sha256 is not None and actual_file_sha != expected_sha256:
        raise ValueError(
            f'{pool_path}: file sha256 {actual_file_sha} differs from expected {expected_sha256}'
        )
    raw = json.loads(pool_path.read_text(encoding='utf-8'))
    if raw.get('schema') != gen_pool.VAL128_GRPO_POOL_SCHEMA:
        raise ValueError(f'{pool_path}: unexpected schema {raw.get("schema")!r}')

    if require_qualified_recipe:
        recipe = raw.get('recipe')
        if not isinstance(recipe, Mapping):
            raise ValueError(f'{pool_path}: missing recipe mapping')
        expected_recipe: dict[str, Any] = {
            'draws_per_prompt': 8,
            'temperature': 1.0,
            'top_p': 1.0,
            'top_k': 0,
            'repetition_penalty': 1.0,
            'scorer': 'flexible-v3',
        }
        if require_prod_recipe:
            expected_recipe['cap_tokens'] = 1024
        for key, want in expected_recipe.items():
            got = recipe.get(key)
            if isinstance(want, float):
                ok = got is not None and not isinstance(got, bool) and math.isclose(
                    float(got), want, rel_tol=1e-9, abs_tol=1e-12
                )
            else:
                ok = (got == want and type(got) is type(want))
            if not ok:
                raise ValueError(f'{pool_path}: recipe.{key}={got!r}, expected {want!r}')

    windows = raw.get('windows')
    if not isinstance(windows, list) or not windows:
        raise ValueError(f'{pool_path}: windows must be a non-empty list')

    actual_pool_sha = _canonical_sha256(windows)
    if raw.get('pool_sha256') != actual_pool_sha:
        raise ValueError(
            f'{pool_path}: pool_sha256 {raw.get("pool_sha256")!r} != computed {actual_pool_sha!r}'
        )
    if 'payload_sha256' in raw:
        body = {k: v for k, v in raw.items() if k != 'payload_sha256'}
        actual_payload_sha = _canonical_sha256(body)
        if raw['payload_sha256'] != actual_payload_sha:
            raise ValueError(
                f'{pool_path}: payload_sha256 {raw["payload_sha256"]!r} != computed {actual_payload_sha!r}'
            )

    seen_ids: list[str] = []
    normalized_windows: list[dict[str, Any]] = []
    for idx, item in enumerate(windows):
        if not isinstance(item, Mapping):
            raise ValueError(f'{pool_path}: item {idx} is not a mapping')
        qid = str(item.get('id') or item.get('group_id') or '')
        if not qid:
            raise ValueError(f'{pool_path}: item {idx} missing id/group_id')
        seen_ids.append(qid)
        prompt_ids = gen_pool.extract_prompt_token_ids(item)
        if not prompt_ids:
            raise ValueError(f'{pool_path}: item {qid} missing prompt input_ids')
        if expected_prompt_ids is not None:
            if qid not in expected_prompt_ids:
                raise ValueError(f'{pool_path}: item {qid} not in expected validation prompts')
            want_pids = [int(t) for t in expected_prompt_ids[qid]]
            if prompt_ids != want_pids:
                raise ValueError(
                    f'{pool_path}: item {qid} prompt input_ids len={len(prompt_ids)} differ from '
                    f'frozen prompt-only len={len(want_pids)} (possible gold-completion contamination)'
                )
        draws = item.get('draws')
        if not isinstance(draws, list) or not draws:
            raise ValueError(f'{pool_path}: item {qid} missing draws')
        norm_draws: list[dict[str, Any]] = []
        for d_idx, d in enumerate(draws):
            reward = d.get('reward_v3')
            if type(reward) is bool or reward not in (0, 1):
                raise ValueError(f'{pool_path}: {qid} draw {d_idx} invalid reward_v3={reward!r}')
            gen_ids = d.get('generated_token_ids')
            mask = d.get('completion_mask')
            if not isinstance(gen_ids, list) or not gen_ids or mask != [1] * len(gen_ids):
                raise ValueError(f'{pool_path}: {qid} draw {d_idx} invalid generated_token_ids or completion_mask')
            norm_draw = dict(d)
            norm_draw.setdefault('group_id', qid)
            norm_draw.setdefault('draw_index', d_idx)
            norm_draw.setdefault('draw_id', f'{qid}:draw:{d_idx}')
            norm_draw.setdefault('capped', False)
            norm_draws.append(norm_draw)
        norm_item = dict(item)
        norm_item['id'] = qid
        norm_item['input_ids'] = prompt_ids
        norm_item['prompt_tokens'] = len(prompt_ids)
        norm_item['draws'] = norm_draws
        normalized_windows.append(norm_item)

    if expected_ids is not None and seen_ids != list(expected_ids):
        raise ValueError(f'{pool_path}: question IDs/order do not match frozen validation set')

    out = dict(raw)
    out['windows'] = normalized_windows
    out['file_sha256'] = actual_file_sha
    return out


def _resolve_pad_token_id(model_dir: str | Path, fallback_eos: int | None = None) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    if tok.eos_token_id is not None:
        return int(tok.eos_token_id)
    if fallback_eos is not None:
        return int(fallback_eos)
    raise ValueError(f'unable to resolve pad_token_id from {model_dir}')


def _load_causal_policy(base_model_dir: str | Path, adapter_or_model_dir: str | Path | None, *, device: str) -> Any:
    from transformers import AutoModelForCausalLM

    target_dir = Path(adapter_or_model_dir) if adapter_or_model_dir is not None else Path(base_model_dir)
    if adapter_or_model_dir is not None and (target_dir / 'adapter_config.json').is_file():
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(
            str(base_model_dir),
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation='eager',
        )
        model = PeftModel.from_pretrained(base, str(target_dir), is_trainable=False).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(target_dir),
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation='eager',
        ).to(device)
    model.eval()
    return model


def _offgrpo_reference_child_worker(payload: Mapping[str, Any]) -> dict[str, Any]:
    set_ieee_precision()
    return _evaluate_offgrpo_references_impl(**dict(payload))


def _evaluate_offgrpo_references_impl(
    *,
    base_model_dir: str | Path,
    dense_adapter_dir: str | Path,
    val128_pool_path: str | Path,
    out_dir: str | Path,
    tis_cap: float = ogp.DEFAULT_TIS_CAP,
    batch_size: int = 8,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    device: str = 'cpu',
    val_questions: Mapping[str, Mapping[str, Any]] | None = None,
    val_question_ids: Sequence[str] | None = None,
    cohort150_questions: Mapping[str, Mapping[str, Any]] | None = None,
    cohort150_question_ids: Sequence[str] | None = None,
    cap: int = 1024,
    mode: str = 'rehearsal',
    final_step: int = 16,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = load_val128_grpo_pool(val128_pool_path)
    pool_windows = [pool['windows']]
    pad_id = int(pad_token_id) if pad_token_id is not None else _resolve_pad_token_id(base_model_dir, eos_token_id)

    base_model = _load_causal_policy(base_model_dir, None, device=device)
    ref_log_probs = rgrpo.precompute_base_log_probs(
        base_model,
        pool_windows,
        pad_token_id=pad_id,
        batch_size=int(batch_size),
    )
    untuned_tis = rgrpo.evaluate_tis_surrogate(
        base_model,
        pool_windows,
        ref_log_probs,
        tis_cap=float(tis_cap),
        pad_token_id=pad_id,
        batch_size=int(batch_size),
        deterministic_masks=True,
    )

    dense_model = _load_causal_policy(base_model_dir, dense_adapter_dir, device=device)
    dense_tis = rgrpo.evaluate_tis_surrogate(
        dense_model,
        pool_windows,
        ref_log_probs,
        tis_cap=float(tis_cap),
        pad_token_id=pad_id,
        batch_size=int(batch_size),
        deterministic_masks=True,
    )

    # Exact full-vocab KL(pi_dense || pi_base) on the same validation pool for analytical Phase C beta_kl calibration.
    exact_kl_rev_sum = 0.0
    exact_kl_fwd_sum = 0.0
    exact_kl_tok = 0
    flat_pairs: list[tuple[list[int], list[int]]] = []
    for win in pool_windows:
        for row in win:
            p_ids = [int(t) for t in row['input_ids']]
            for draw in sorted(row['draws'], key=lambda d: int(d['draw_index'])):
                flat_pairs.append((p_ids, [int(t) for t in draw['generated_token_ids']]))
    flat_pairs.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
    with torch.inference_mode():
        for start in range(0, len(flat_pairs), int(batch_size)):
            chunk_pairs = flat_pairs[start:start + int(batch_size)]
            ids, att, pos, spans = rgrpo._right_pad_sequences(chunk_pairs, pad_token_id=pad_id, device=device)
            base_logits = base_model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits
            dense_logits = dense_model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits
            _, rev_s, fwd_s = rgrpo._exact_span_kl(dense_logits, base_logits, spans, mode='exact_reverse')
            exact_kl_rev_sum += rev_s
            exact_kl_fwd_sum += fwd_s
            exact_kl_tok += sum(n_tok for _, n_tok in spans)
            del base_logits, dense_logits
    dense_exact_kl_rev = exact_kl_rev_sum / float(max(exact_kl_tok, 1))
    dense_exact_kl_fwd = exact_kl_fwd_sum / float(max(exact_kl_tok, 1))

    scaled = ogp.compute_offgrpo_scaled_lambda(untuned_tis['tis_surrogate'], dense_tis['tis_surrogate'])
    beta_kl_analytical = (
        float(scaled['delta_j_offgrpo']) / (2.0 * dense_exact_kl_rev)
        if dense_exact_kl_rev > 1e-12
        else None
    )
    greedy_metrics: dict[str, Any] = {}
    if val_questions is not None and val_question_ids is not None and eos_token_id is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
        decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
        greedy_root = out.parent / 'reference_greedy'
        for name, mdl, step_num in (('untuned', base_model, 0), ('dense_grpo', dense_model, 64)):
            gv = reval.evaluate_greedy(
                mdl,
                val_questions,
                val_question_ids,
                greedy_root / f'{name}-step-{step_num}' / 'greedy-val',
                arm=name,
                step=step_num,
                cohort='gsm8k-train-val128',
                decode=decode,
                pad_token_id=pad_id,
                eos_token_id=int(eos_token_id),
                cap=int(cap),
                batch_size=int(batch_size),
                final_step=int(final_step),
                mode=mode,
            )
            greedy_metrics[name] = {
                'val_accuracy': gv['scores']['accuracy'],
                'val_mean_tokens': gv['scores'].get('mean_completion_tokens'),
            }
            if mode == 'production' and cohort150_questions is not None and cohort150_question_ids is not None:
                gc150 = reval.evaluate_greedy(
                    mdl,
                    cohort150_questions,
                    cohort150_question_ids,
                    greedy_root / f'{name}-step-{step_num}' / 'greedy-cohort150',
                    arm=name,
                    step=step_num,
                    cohort=reval.COHORT150_NAME,
                    decode=decode,
                    pad_token_id=pad_id,
                    eos_token_id=int(eos_token_id),
                    cap=int(cap),
                    batch_size=int(batch_size),
                    final_step=step_num,
                    mode=mode,
                )
                greedy_metrics[name]['cohort150_accuracy'] = gc150['scores']['accuracy']

    summary: dict[str, Any] = {
        'schema': HEADROOM_SCHEMA,
        'val128_pool_file_sha256': pool['file_sha256'],
        'val128_pool_sha256': pool['pool_sha256'],
        'base_model_sha256': base_hash_once_dir(base_model_dir),
        'dense_adapter_sha256': base_hash_once_dir(dense_adapter_dir),
        'tis_cap': float(tis_cap),
        'j_untuned': float(scaled['j_untuned']),
        'j_dense': float(scaled['j_dense']),
        'delta_j_offgrpo': float(scaled['delta_j_offgrpo']),
        'gold_headroom': float(scaled['gold_headroom']),
        'headroom_ratio': float(scaled['headroom_ratio']),
        'lambda_matched_ref': float(scaled['lambda_matched_ref']),
        'lambda_scaled': float(scaled['lambda_scaled']),
        'untuned_kl_k3': float(untuned_tis['kl_k3']),
        'dense_kl_k3': float(dense_tis['kl_k3']),
        'dense_exact_kl_reverse': float(dense_exact_kl_rev),
        'dense_exact_kl_forward': float(dense_exact_kl_fwd),
        'beta_kl_analytical': float(beta_kl_analytical) if beta_kl_analytical is not None else None,
        'greedy': greedy_metrics,
    }
    summary['summary_sha256'] = _canonical_sha256(summary)
    au.seal_run(out, {'offline_grpo_headroom.json': summary})
    return summary


def evaluate_offgrpo_references(
    *,
    base_model_dir: str | Path,
    dense_adapter_dir: str | Path,
    val128_pool_path: str | Path,
    out_dir: str | Path,
    tis_cap: float = ogp.DEFAULT_TIS_CAP,
    batch_size: int = 8,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    device: str = 'cpu',
    val_questions: Mapping[str, Mapping[str, Any]] | None = None,
    val_question_ids: Sequence[str] | None = None,
    cohort150_questions: Mapping[str, Mapping[str, Any]] | None = None,
    cohort150_question_ids: Sequence[str] | None = None,
    cap: int = 1024,
    mode: str = 'rehearsal',
    final_step: int = 16,
    use_child_process: bool = False,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    """Evaluate untuned and dense Offline-GRPO references and seal ``offline_grpo_headroom.json``."""
    payload = {
        'base_model_dir': str(base_model_dir),
        'dense_adapter_dir': str(dense_adapter_dir),
        'val128_pool_path': str(val128_pool_path),
        'out_dir': str(out_dir),
        'tis_cap': float(tis_cap),
        'batch_size': int(batch_size),
        'pad_token_id': pad_token_id,
        'eos_token_id': eos_token_id,
        'device': str(device),
        'val_questions': dict(val_questions) if val_questions is not None else None,
        'val_question_ids': list(val_question_ids) if val_question_ids is not None else None,
        'cohort150_questions': dict(cohort150_questions) if cohort150_questions is not None else None,
        'cohort150_question_ids': list(cohort150_question_ids) if cohort150_question_ids is not None else None,
        'cap': int(cap),
        'mode': str(mode),
        'final_step': int(final_step),
    }
    if use_child_process:
        return reval.run_in_child_process(
            'pilot_eval.rewire_offgrpo_launch',
            '_offgrpo_reference_child_worker',
            payload,
        )
    return _evaluate_offgrpo_references_impl(**payload)


def verify_headroom_summary(
    path_or_dir: str | Path,
    *,
    expected_pool_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify ``offline_grpo_headroom.json`` seal, hash integrity, and lambda calibration math."""
    target = Path(path_or_dir)
    summary_path = target / 'offline_grpo_headroom.json' if target.is_dir() else target
    if not summary_path.is_file():
        raise ValueError(f'headroom summary not found: {summary_path}')
    seal_dir = summary_path.parent
    if (seal_dir / 'complete.json').is_file():
        au.verify_run(seal_dir)
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('schema') != HEADROOM_SCHEMA:
        raise ValueError(f'{summary_path}: unexpected schema {summary.get("schema")!r}')
    body = {k: v for k, v in summary.items() if k != 'summary_sha256'}
    expected_sha = _canonical_sha256(body)
    if summary.get('summary_sha256') != expected_sha:
        raise ValueError(
            f'{summary_path}: summary_sha256 {summary.get("summary_sha256")!r} != computed {expected_sha!r}'
        )
    if expected_pool_sha256 is not None:
        if expected_pool_sha256 not in (summary.get('val128_pool_file_sha256'), summary.get('val128_pool_sha256')):
            raise ValueError(
                f'{summary_path}: val128_pool_file_sha256 differs from expected {expected_pool_sha256}'
            )
    recomputed = ogp.compute_offgrpo_scaled_lambda(summary['j_untuned'], summary['j_dense'])
    for key in ('delta_j_offgrpo', 'headroom_ratio', 'lambda_scaled'):
        if not math.isclose(float(summary[key]), float(recomputed[key]), rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f'{summary_path}: {key}={summary[key]!r} differs from recomputed {recomputed[key]!r}'
            )
    return summary


# --- Two-sided scout gate routing (OG-D3) -----------------------------------------------------------

def _arm_by_seed(record: Mapping[str, Any], seed: int) -> str | None:
    for arm, cfg in record.get('arms', {}).items():
        if int(cfg['seed']) == int(seed):
            return str(arm)
    return None


def chain_record(record: Mapping[str, Any], *, only_arm: str | None = None) -> dict[str, Any]:
    """Scope chain ``run_id`` and ``arms`` to ``only_arm`` when executing one production arm."""
    base_id = rc.chain_run_id(record)
    if only_arm is not None:
        if only_arm not in record['arms']:
            raise LaunchRefused(f'unknown --only-arm {only_arm!r}; valid arms: {list(record["arms"])}')
        return dict(record, arms={only_arm: record['arms'][only_arm]}, run_id=f'{base_id}-{only_arm}')
    return dict(record, run_id=base_id)


def build_gate_receipt(
    *,
    arm: str,
    survivor_count: int,
    current_lambda: float,
    run_id: str,
    summary_sha256: str,
    min_survivors: int = ogp.SURVIVOR_MIN,
    max_survivors: int = ogp.SURVIVOR_MAX,
    factor: float = ogp.CONDITIONAL_LAMBDA_FACTOR,
    seed: int = 42,
    arm_dir: str | Path | None = None,
    arm_plan_sha256: str | None = None,
    training_complete_sha256: str | None = None,
    arm_evidence_complete_sha256: str | None = None,
    final_step: int | None = None,
    final_state_sha256: str | None = None,
    inputs_sha256: Mapping[str, Any] | None = None,
    code_commit: str | None = None,
    executable_sha256: str | None = None,
) -> dict[str, Any]:
    """Create a cryptographically self-sealed scout gate receipt encoding ``[4, 40]`` routing."""
    gate = ogp.classify_scout_gate(
        survivor_count,
        current_lambda=current_lambda,
        min_survivors=min_survivors,
        max_survivors=max_survivors,
        factor=factor,
    )
    decision = gate['decision']
    if decision == 'pass':
        authorized_next_arm = 'r1_s43'
    elif decision == 'trigger-run-b1-lower':
        authorized_next_arm = 'r1_s42_b1'
    elif decision == 'trigger-run-b2-higher':
        authorized_next_arm = 'r1_s42_b2'
    else:
        raise ValueError(f'unsupported gate decision {decision!r}')

    receipt: dict[str, Any] = {
        'schema': GATE_RECEIPT_SCHEMA,
        'arm': str(arm),
        'seed': int(seed),
        'run_id': str(run_id),
        'summary_sha256': str(summary_sha256),
        'survivor_count': int(survivor_count),
        'survivor_min': int(min_survivors),
        'survivor_max': int(max_survivors),
        'conditional_lambda_factor': float(factor),
        'current_lambda': float(current_lambda),
        'decision': decision,
        'authorized_next_arm': authorized_next_arm,
        'next_lambda': float(gate['next_lambda']),
        'arm_dir': str(Path(arm_dir).resolve()) if arm_dir is not None else None,
        'arm_plan_sha256': arm_plan_sha256,
        'training_complete_sha256': training_complete_sha256,
        'arm_evidence_complete_sha256': arm_evidence_complete_sha256,
        'final_step': int(final_step) if final_step is not None else None,
        'final_state_sha256': final_state_sha256,
        'inputs_sha256': dict(inputs_sha256) if inputs_sha256 is not None else None,
        'code_commit': code_commit,
        'executable_sha256': executable_sha256,
    }
    receipt['receipt_sha256'] = _canonical_sha256(receipt)
    return receipt


def check_scout_gate(
    arm_dir: str | Path,
    *,
    expected_plan: Mapping[str, Any] | None = None,
    require_exact_plan_sha: bool = False,
    expected_final_step: int | None = None,
    expected_inputs_sha256: Mapping[str, Any] | None = None,
    expected_code_commit: str | None = None,
    expected_executable_sha256: str | None = None,
    min_survivors: int = ogp.SURVIVOR_MIN,
    max_survivors: int = ogp.SURVIVOR_MAX,
    factor: float = ogp.CONDITIONAL_LAMBDA_FACTOR,
    headroom_summary: str | Path | None = None,
    summary_sha256: str | None = None,
    run_id: str | None = None,
    write_receipt: str | Path | None = None,
) -> dict[str, Any]:
    """Independently verify a completed scout arm's checkpoint & gate survivors, then build its bound receipt."""
    from safetensors.torch import load_file

    root = Path(arm_dir)
    ev_dir = root / rc.ARM_EVIDENCE_DIR
    ev_seal_sha = None
    if (ev_dir / 'complete.json').is_file():
        au.verify_run(ev_dir)
        rc.restore_arm_evidence(root)
        ev_seal_sha = file_hash(ev_dir / 'complete.json')

    plan_path = root / 'plan.json'
    arm_seal_path = root / rckpt.ARM_SEAL
    if not plan_path.is_file() or not arm_seal_path.is_file():
        raise LaunchRefused(f'{root}: missing plan.json or {rckpt.ARM_SEAL} (incomplete scout arm)')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    arm_seal = json.loads(arm_seal_path.read_text(encoding='utf-8'))

    if expected_plan is not None:
        if plan.get('arm') != expected_plan.get('arm') or int(plan['seed']) != int(expected_plan['seed']):
            raise LaunchRefused(
                f'{root}: plan arm/seed {(plan.get("arm"), plan.get("seed"))} != expected '
                f'{(expected_plan.get("arm"), expected_plan.get("seed"))}'
            )
        if require_exact_plan_sha and plan.get('plan_sha256') != expected_plan.get('plan_sha256'):
            raise LaunchRefused(f'{root}: plan_sha256 differs from expected registered plan')

    if expected_code_commit is not None and arm_seal.get('code_commit') != expected_code_commit:
        raise LaunchRefused(f'{root}: arm code_commit differs from {expected_code_commit}')
    if expected_executable_sha256 is not None and plan.get('executable_sha256') != expected_executable_sha256:
        raise LaunchRefused(f'{root}: arm executable_sha256 differs from {expected_executable_sha256}')
    if expected_inputs_sha256 is not None and plan.get('inputs') != dict(expected_inputs_sha256):
        raise LaunchRefused(f'{root}: arm inputs digest mismatch vs current launch record')

    rckpt.verify_arm(root, plan, runtime_sha256=arm_seal.get('runtime_sha256'), code_commit=arm_seal.get('code_commit'))
    final_step = int(expected_final_step if expected_final_step is not None else plan['checkpoints'][-1])
    state_path = rckpt.checkpoint_dir(root, final_step) / rckpt.STATE_FILE
    if not state_path.is_file():
        raise LaunchRefused(f'{root}: missing final checkpoint state {state_path}')

    tensors = load_file(str(state_path))
    la_map = {int(k.split('.')[2]): t for k, t in tensors.items() if k.endswith('.rewire_log_alpha')}
    hc_cfg = plan['settings']['hard_concrete']
    counts = hc.count_gates(
        la_map,
        frozen=True,
        beta=float(hc_cfg['beta']),
        gamma=float(hc_cfg['gamma']),
        zeta=float(hc_cfg['zeta']),
    )
    survivors_n = int(counts['total']['binary_survivors'])

    resolved_summary_sha = summary_sha256 or ''
    if headroom_summary is not None:
        headroom_info = verify_headroom_summary(headroom_summary)
        resolved_summary_sha = headroom_info['summary_sha256']

    receipt = build_gate_receipt(
        arm=str(plan['arm']),
        survivor_count=survivors_n,
        current_lambda=float(plan['settings']['objective']['l0_lambda']),
        run_id=str(run_id or plan['run_id']),
        summary_sha256=resolved_summary_sha,
        min_survivors=int(min_survivors),
        max_survivors=int(max_survivors),
        factor=float(factor),
        seed=int(plan['seed']),
        arm_dir=root,
        arm_plan_sha256=str(plan['plan_sha256']),
        training_complete_sha256=file_hash(arm_seal_path),
        arm_evidence_complete_sha256=ev_seal_sha,
        final_step=final_step,
        final_state_sha256=file_hash(state_path),
        inputs_sha256=plan.get('inputs'),
        code_commit=arm_seal.get('code_commit'),
        executable_sha256=plan.get('executable_sha256'),
    )
    if write_receipt is not None:
        out_p = Path(write_receipt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return receipt


def verify_gate_receipt(
    path_or_dict: str | Path | Mapping[str, Any],
    *,
    expected_lambda: float | None = None,
    expected_run_id: str | None = None,
    expected_summary_sha256: str | None = None,
    expected_min_survivors: int | None = None,
    expected_max_survivors: int | None = None,
    expected_factor: float | None = None,
    expected_seed: int | None = None,
    expected_arm: str | None = None,
    expected_plan: Mapping[str, Any] | None = None,
    require_exact_plan_sha: bool = False,
    expected_final_step: int | None = None,
    expected_inputs_sha256: Mapping[str, Any] | None = None,
    expected_code_commit: str | None = None,
    expected_executable_sha256: str | None = None,
    scout_arm_dir: str | Path | None = None,
    headroom_summary: str | Path | None = None,
    require_completed_arm: bool = False,
) -> dict[str, Any]:
    """Verify integrity, gate classification, and optional live-arm binding of a scout gate receipt."""
    if isinstance(path_or_dict, Mapping):
        receipt = dict(path_or_dict)
        label = '<receipt-dict>'
    else:
        rpath = Path(path_or_dict)
        if not rpath.is_file():
            raise ValueError(f'gate receipt does not exist: {rpath}')
        receipt = json.loads(rpath.read_text(encoding='utf-8'))
        label = str(rpath)

    if receipt.get('schema') != GATE_RECEIPT_SCHEMA:
        raise ValueError(f'{label}: unexpected gate receipt schema {receipt.get("schema")!r}')
    body = {k: v for k, v in receipt.items() if k != 'receipt_sha256'}
    expected_sha = _canonical_sha256(body)
    if receipt.get('receipt_sha256') != expected_sha:
        raise ValueError(f'{label}: receipt_sha256 mismatch')

    if expected_arm is not None and receipt.get('arm') != expected_arm:
        raise ValueError(f'{label}: arm {receipt.get("arm")!r} != expected {expected_arm!r}')
    if expected_seed is not None and int(receipt.get('seed', -1)) != int(expected_seed):
        raise ValueError(f'{label}: seed {receipt.get("seed")!r} != expected {expected_seed!r}')

    min_surv = int(expected_min_survivors if expected_min_survivors is not None else receipt['survivor_min'])
    max_surv = int(expected_max_survivors if expected_max_survivors is not None else receipt['survivor_max'])
    factor = float(expected_factor if expected_factor is not None else receipt['conditional_lambda_factor'])
    if int(receipt['survivor_min']) != min_surv or int(receipt['survivor_max']) != max_surv or not math.isclose(
        float(receipt['conditional_lambda_factor']), factor, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(
            f'{label}: receipt gate thresholds/factor ({receipt["survivor_min"]}, {receipt["survivor_max"]}, '
            f'{receipt["conditional_lambda_factor"]}) differ from expected ({min_surv}, {max_surv}, {factor})'
        )

    recomputed = ogp.classify_scout_gate(
        int(receipt['survivor_count']),
        current_lambda=float(receipt['current_lambda']),
        min_survivors=min_surv,
        max_survivors=max_surv,
        factor=factor,
    )
    if receipt.get('decision') != recomputed['decision']:
        raise ValueError(
            f'{label}: decision {receipt.get("decision")!r} disagrees with recomputed {recomputed["decision"]!r}'
        )
    if not math.isclose(float(receipt['next_lambda']), float(recomputed['next_lambda']), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f'{label}: next_lambda disagrees with recomputed gate lambda')
    if expected_lambda is not None and not math.isclose(
        float(receipt['current_lambda']), float(expected_lambda), rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError(
            f'{label}: current_lambda {receipt["current_lambda"]} != expected {expected_lambda}'
        )
    if expected_run_id is not None and receipt.get('run_id') != expected_run_id:
        raise ValueError(f'{label}: run_id {receipt.get("run_id")!r} != expected {expected_run_id!r}')
    if expected_summary_sha256 is not None and receipt.get('summary_sha256') != expected_summary_sha256:
        raise ValueError(f'{label}: summary_sha256 mismatch')

    if require_completed_arm:
        target_dir = scout_arm_dir if scout_arm_dir is not None else receipt.get('arm_dir')
        if not target_dir or not receipt.get('arm_plan_sha256') or not receipt.get('training_complete_sha256') or not receipt.get('final_state_sha256'):
            raise LaunchRefused(
                f'{label}: receipt lacks completed scout arm cryptographic bindings (arm_dir/plan/seal/state)'
            )
        live = check_scout_gate(
            target_dir,
            expected_plan=expected_plan,
            require_exact_plan_sha=require_exact_plan_sha,
            expected_final_step=expected_final_step,
            expected_inputs_sha256=expected_inputs_sha256,
            expected_code_commit=expected_code_commit,
            expected_executable_sha256=expected_executable_sha256,
            min_survivors=min_surv,
            max_survivors=max_surv,
            factor=factor,
            headroom_summary=headroom_summary,
            summary_sha256=receipt.get('summary_sha256'),
            run_id=receipt.get('run_id'),
        )
        for key in (
            'arm', 'seed', 'arm_plan_sha256', 'training_complete_sha256', 'final_state_sha256',
            'survivor_count', 'decision', 'current_lambda', 'inputs_sha256', 'summary_sha256',
        ):
            if live.get(key) != receipt.get(key):
                raise LaunchRefused(f'{label}: live scout arm {key} differs from gate receipt')
        return live

    return receipt


def _is_gated_next_arm(canonical: str, record: Mapping[str, Any] | None = None) -> bool:
    if canonical in ('r1_s43', 'r1_s42_b1', 'r1_s42_b2') or canonical.endswith('-s43'):
        return True
    if record is not None and canonical in record.get('arms', {}) and int(record['arms'][canonical]['seed']) == 43:
        return True
    return False


def resolve_arm_order(
    requested_arm: str,
    *,
    gate_receipt: Mapping[str, Any] | str | Path | None = None,
    available_arms: Sequence[str] | None = None,
    record: Mapping[str, Any] | None = None,
) -> str:
    """Resolve and gate-authorize a requested arm identifier (supports production & alias names)."""
    if available_arms and requested_arm in available_arms:
        canonical = requested_arm
    elif record is not None and requested_arm in record.get('arms', {}):
        canonical = requested_arm
    else:
        canonical = ARM_ALIASES.get(requested_arm, requested_arm)

    if _is_gated_next_arm(canonical, record=record):
        if gate_receipt is None:
            raise ValueError(f'arm {canonical!r} requires a verified scout gate receipt')
        verified = verify_gate_receipt(gate_receipt)
        authorized = verified['authorized_next_arm']
        if canonical in ('r1_s42_b1', 'r1_s42_b2'):
            if canonical != authorized:
                raise ValueError(
                    f'arm {canonical!r} is refused by scout gate decision {verified["decision"]!r} '
                    f'(authorized={authorized!r}, survivors={verified["survivor_count"]})'
                )
        elif verified['decision'] != 'pass':
            raise ValueError(
                f'arm {canonical!r} is refused by scout gate decision {verified["decision"]!r} '
                f'(authorized={authorized!r}, survivors={verified["survivor_count"]})'
            )
        return canonical

    return canonical


def resolve_production_arms(
    record: Mapping[str, Any],
    *,
    data: Mapping[str, Any],
    only_arm: str | None = None,
    gate_receipt: Mapping[str, Any] | str | Path | None = None,
    scout_arm_dir: str | Path | None = None,
    headroom_summary: str | Path | None = None,
) -> list[str]:
    """Enforce OG-D3 / OG-D4 on every production entry point: seed 42 first, seed 43 & Run B strictly gated."""
    arms = list(record['arms'].keys())
    if only_arm is not None and only_arm not in record['arms']:
        raise LaunchRefused(f'unknown --only-arm {only_arm!r}; valid arms: {arms}')

    if record['mode'] == 'rehearsal':
        return [only_arm] if only_arm is not None else arms

    s42 = _arm_by_seed(record, 42)
    s43 = _arm_by_seed(record, 43)
    if s42 is None or s43 is None:
        raise LaunchRefused('production OG-D4 requires both seed-42 and seed-43 arms')

    obj = record['objective']
    regime = str(obj['lambda_regime'])
    min_surv = int(obj['survivor_min'])
    max_surv = int(obj['survivor_max'])
    factor = float(obj['conditional_lambda_factor'])
    resolved_headroom = headroom_summary or record['routing']['headroom_summary']
    final_step = int(record['training']['steps'])
    lam = float(obj['l0_lambda'])

    if regime in ('run-b1-lower', 'run-b2-higher'):
        routing_gate = record['routing'].get('gate_receipt')
        if not routing_gate or routing_gate == 'none':
            raise LaunchRefused(f'regime {regime!r} requires routing.gate_receipt from verified Run A seed 42')
        expected_decision = 'trigger-run-b1-lower' if regime == 'run-b1-lower' else 'trigger-run-b2-higher'
        headroom_info = verify_headroom_summary(
            resolved_headroom,
            expected_pool_sha256=data['val_pool']['file_sha256'],
        )
        verified_b_gate = verify_gate_receipt(
            routing_gate,
            expected_lambda=float(headroom_info['lambda_scaled']),
            expected_summary_sha256=headroom_info['summary_sha256'],
            expected_min_survivors=min_surv,
            expected_max_survivors=max_surv,
            expected_factor=factor,
            expected_seed=42,
            expected_final_step=final_step,
            expected_inputs_sha256=data['arm_plans'][s42].get('inputs'),
            expected_code_commit=record['code_commit'],
            expected_executable_sha256=record['executable_sha256'],
            headroom_summary=resolved_headroom,
            require_completed_arm=True,
        )
        arm_str = str(verified_b_gate['arm'])
        if int(verified_b_gate['seed']) != 42 or ('-b1-' in arm_str or '-b2-' in arm_str):
            raise LaunchRefused(
                f'regime {regime!r} must originate from Run A seed-42 scout, got arm={arm_str!r}, seed={verified_b_gate["seed"]}'
            )
        if verified_b_gate['decision'] != expected_decision:
            raise LaunchRefused(
                f'regime {regime!r} refused by Run A seed-42 gate decision {verified_b_gate["decision"]!r}'
            )
        if not math.isclose(lam, float(verified_b_gate['next_lambda']), rel_tol=1e-9, abs_tol=1e-12):
            raise LaunchRefused(
                f'objective.l0_lambda ({lam}) differs from Run A gate next_lambda ({verified_b_gate["next_lambda"]})'
            )

    if only_arm is None or only_arm == s42:
        return [s42]

    # Running seed-43 replication strictly requires a completed, bound seed-42 scout receipt with decision == 'pass'.
    if gate_receipt is None:
        raise LaunchRefused(
            f'running production {only_arm!r} requires a verified gate receipt from completed {s42!r}'
        )
    verified_s42 = verify_gate_receipt(
        gate_receipt,
        expected_lambda=lam,
        expected_arm=s42,
        expected_seed=42,
        expected_min_survivors=min_surv,
        expected_max_survivors=max_surv,
        expected_factor=factor,
        expected_plan=data['arm_plans'][s42],
        require_exact_plan_sha=True,
        expected_final_step=final_step,
        expected_inputs_sha256=data['arm_plans'][s42].get('inputs'),
        expected_code_commit=record['code_commit'],
        expected_executable_sha256=record['executable_sha256'],
        scout_arm_dir=scout_arm_dir,
        headroom_summary=resolved_headroom,
        require_completed_arm=True,
    )
    if verified_s42['decision'] != 'pass':
        raise LaunchRefused(
            f'production {s43!r} refused by scout {s42!r} gate decision {verified_s42["decision"]!r} '
            f'(survivors={verified_s42["survivor_count"]})'
        )
    return [s43]


# --- Qualification suite ----------------------------------------------------------------------------

class OffGRPOQualification:
    """Offline-GRPO sparse rewiring pre-production checks."""

    def __init__(
        self,
        *,
        record: Mapping[str, Any],
        backend: rc.RewireBackend,
        pool_windows: Sequence[Sequence[Mapping[str, Any]]],
        pool_meta: Mapping[str, Any],
        val_pool_windows: Sequence[Sequence[Mapping[str, Any]]],
        arm_plans: Mapping[str, Mapping[str, Any]],
        local_root: Path,
        base_hash_fn: Callable[[], str] | None = None,
        cpu_test_mode: bool = False,
    ) -> None:
        self.record = dict(record)
        self.backend = backend
        self.pool_windows = pool_windows
        self.pool_meta = dict(pool_meta)
        self.val_pool_windows = val_pool_windows
        self.arm_plans = arm_plans
        self.local_root = Path(local_root)
        self.cpu_test_mode = bool(cpu_test_mode)
        self.base_hash_fn = base_hash_fn or frozen_base_hash_once(
            backend,
            model_dir=self.record['inputs']['model_dir'],
            verify_bundle=(not self.cpu_test_mode and hasattr(backend, 'bundle')),
        )

    def _fresh_rewired_model(self, *, rank: int = 1, seed: int = 42) -> Any:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            self.record['inputs']['model_dir'],
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation='eager',
        ).to(self.backend.device)
        hc_cfg = self.record['hard_concrete']
        rm.install(
            model,
            rank=int(rank),
            seed=int(seed),
            mask_init=float(hc_cfg['log_alpha_init']),
        )
        return model

    def check_disk_and_precision(self) -> tuple[bool, bool]:
        work_dir = Path(self.record['inputs']['work_dir'])
        usage = self.backend.probes.get('disk_usage', shutil.disk_usage)(work_dir)
        free_ok = usage.free >= 1024 * 1024 if self.cpu_test_mode else (usage.free / 1e9) >= self.record['disk']['min_free_gb']
        probs = self.backend.precision_problems()
        return bool(free_ok), (len(probs) == 0)

    def _model_context_limit(self, model: Any | None = None) -> int:
        if model is not None and getattr(model, 'config', None) is not None:
            return int(getattr(model.config, 'max_position_embeddings', 32768))
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(self.record['inputs']['model_dir'], local_files_only=True)
        return int(getattr(cfg, 'max_position_embeddings', 32768))

    def _pad_id(self) -> int:
        return _resolve_pad_token_id(
            self.record['inputs']['model_dir'],
            self.record['evaluation']['eos_token_id'],
        )

    def check_zero_update_recompute_batched_and_step1(self) -> dict[str, bool]:
        q = self.record['qualification']
        pad_id = self._pad_id()
        d_const = float(self.pool_meta['d_const_tokens'])
        tis_cap = float(self.record['objective']['tis_cap'])
        beta_kl = float(self.record['objective']['beta_kl'])
        kl_mode = str(self.record['objective'].get('kl_mode', 'k3'))
        loss_type = str(self.record['objective'].get('loss_type', 'one-sided-tis-cispo'))
        mb_draws = int(self.record['data']['microbatch_draws'])
        first_arm = next(iter(self.arm_plans))
        plan = self.arm_plans[first_arm]
        teacher_model = (
            _load_causal_policy(
                self.record['inputs']['model_dir'],
                self.record['inputs']['offline_grpo_adapter'],
                device=str(self.backend.device),
            )
            if loss_type == 'forward-kl-distill'
            else None
        )

        model = self._fresh_rewired_model(rank=1, seed=42)
        sample_ids = torch.tensor(
            [self.pool_windows[0][0]['input_ids']], dtype=torch.long, device=self.backend.device
        )
        if not rm.zero_change(model, sample_ids):
            return {k: False for k in ('zero_update', 'recompute', 'batched_vs_singleton', 'step1_push', 'cached_vs_forced')}

        ref_lp = rgrpo.precompute_base_log_probs(
            model,
            [self.pool_windows[0]],
            pad_token_id=pad_id,
            batch_size=4,
        )
        init_eval = rgrpo.evaluate_tis_surrogate(
            model,
            [self.pool_windows[0][:1]],
            ref_lp,
            tis_cap=tis_cap,
            pad_token_id=pad_id,
            batch_size=4,
            deterministic_masks=True,
        )

        win0 = self.pool_windows[0]
        src = rgrpo.OfflinePoolWindowSource(
            [win0],
            [[str(row['id']) for row in win0]],
            ref_lp,
            prompts_per_mask=int(self.record['data']['prompts_per_mask']),
        )
        hc_cfg = self.record['hard_concrete']
        cache = hc.SharedMaskCache(
            seed=1042,
            group_size=int(self.record['data']['prompts_per_mask']),
            device=self.backend.device,
            beta=float(hc_cfg['beta']),
            gamma=float(hc_cfg['gamma']),
            zeta=float(hc_cfg['zeta']),
        )
        wb = src.get_window(1, model, cache)
        layer_shapes = {m.layer: tuple(m.rewire_log_alpha.shape) for m in rm.modules(model)}

        # Batched vs singleton parity with fixed group u.
        rm.set_gate(model, cache.gate)
        try:
            cache.begin_step(1, len(wb.prompt_ids))
            u_draw = cache.draw_group(layer_shapes, dtype=torch.float32)
            u_saved = {k: v.detach().clone() for k, v in u_draw.items()}
            model.train()
            model.zero_grad(set_to_none=True)
            rgrpo.backward_mask_group(
                model, wb, p_start=0, p_end=wb.mask_groups[0][1],
                d_const_tokens=d_const, tis_cap=tis_cap, beta_kl=beta_kl,
                kl_mode=kl_mode, loss_type=loss_type, teacher_model=teacher_model,
                microbatch_draws=mb_draws, pad_token_id=pad_id, skip_zero_advantage=True,
            )
            batched_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

            model.zero_grad(set_to_none=True)
            cache.set_group_u(u_saved)
            for p_idx in range(wb.mask_groups[0][0], wb.mask_groups[0][1]):
                rgrpo.backward_mask_group(
                    model, wb, p_start=p_idx, p_end=p_idx + 1,
                    d_const_tokens=d_const, tis_cap=tis_cap, beta_kl=beta_kl,
                    kl_mode=kl_mode, loss_type=loss_type, teacher_model=teacher_model,
                    microbatch_draws=mb_draws, pad_token_id=pad_id, skip_zero_advantage=True,
                )
            singleton_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            cache.clear()

            max_batch_diff = 0.0
            for n, g_b in batched_grads.items():
                diff = float((g_b - singleton_grads[n]).abs().max().item())
                if diff > max_batch_diff:
                    max_batch_diff = diff
            batched_ok = max_batch_diff <= float(q['cached_vs_forced_abs_max'])

            # Recompute parity: gradient checkpointing off vs non-reentrant on.
            recompute_ok = True
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.zero_grad(set_to_none=True)
            cache.begin_step(2, len(wb.prompt_ids))
            cache.set_group_u(u_saved)
            rgrpo.backward_mask_group(
                model, wb, p_start=0, p_end=wb.mask_groups[0][1],
                d_const_tokens=d_const, tis_cap=tis_cap, beta_kl=beta_kl,
                kl_mode=kl_mode, loss_type=loss_type, teacher_model=teacher_model,
                microbatch_draws=mb_draws, pad_token_id=pad_id, skip_zero_advantage=True,
            )
            ckpt_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            cache.clear()
            model.gradient_checkpointing_disable()
            max_rel = 0.0
            for n, g_a in batched_grads.items():
                denom = max(float(g_a.abs().max().item()), 1e-8)
                rel = float((g_a - ckpt_grads[n]).abs().max().item()) / denom
                if rel > max_rel:
                    max_rel = rel
            if max_rel > float(q['recompute_rel_max']) and max(float(g.abs().max().item()) for g in batched_grads.values()) > 1e-7:
                recompute_ok = False

            # Zero-update verify (all zero advantages -> zero gradients for TIS-CISPO; N/A for distillation).
            if loss_type == 'forward-kl-distill':
                zero_ok = True
            else:
                zero_wb = rgrpo.GRPOWindowBatch(
                    step=1,
                    prompt_ids=wb.prompt_ids[:1],
                    prompt_token_ids=wb.prompt_token_ids[:1],
                    completion_token_ids=wb.completion_token_ids[:8],
                    advantages=[0.0] * 8,
                    ref_log_probs=wb.ref_log_probs[:8],
                    dead_group_fraction=1.0,
                    active_group_fraction=0.0,
                    mask_groups=[(0, 1)],
                    pre_drawn_u=None,
                )
                model.zero_grad(set_to_none=True)
                cache.begin_step(3, 1)
                cache.draw_group(layer_shapes, dtype=torch.float32)
                z_stats = rgrpo.backward_mask_group(
                    model, zero_wb, p_start=0, p_end=1,
                    d_const_tokens=d_const, tis_cap=tis_cap, beta_kl=beta_kl,
                    kl_mode=kl_mode, loss_type=loss_type, teacher_model=teacher_model,
                    microbatch_draws=mb_draws, pad_token_id=pad_id, skip_zero_advantage=True,
                )
                cache.clear()
                if float(beta_kl) > 0.0 or kl_mode in ('exact_reverse', 'exact_forward', 'exact_symmetric'):
                    # KL anchor covers all 8 zero-advantage draws; at step 0 (pi_theta == pi_base), KL gradient is 0
                    # up to FP32 softmax rounding (1 - sum(p) ~ 1e-7) scaled by beta_kl.
                    zero_tol = max(1e-5, 1e-5 * abs(float(beta_kl)))
                    zero_ok = (z_stats['active_draws'] == 0) and (z_stats['kl_draws'] == 8) and all(
                        p.grad is None or float(p.grad.abs().max().item()) <= zero_tol for p in model.parameters()
                    )
                else:
                    zero_ok = (z_stats['active_draws'] == 0) and all(p.grad is None for p in model.parameters())

            # Step-1 push: apply AdamW step and check parameter update moved.
            read_params, mask_params = rgrpo.rt.split_read_and_mask_parameters(model)
            read_before = [p.detach().clone() for p in read_params]
            opt = torch.optim.AdamW(
                [
                    {'params': read_params, 'lr': float(plan['read_lr']), 'betas': (0.9, 0.99), 'eps': 1e-8, 'weight_decay': 0.0},
                    {'params': mask_params, 'lr': float(self.record['optimizer']['masks']['lr']), 'betas': (0.9, 0.99), 'eps': 1e-8, 'weight_decay': 0.0},
                ],
                foreach=False,
            )
            model.zero_grad(set_to_none=True)
            cache.begin_step(1, len(wb.prompt_ids))
            cache.set_group_u(u_saved)
            rgrpo.backward_mask_group(
                model, wb, p_start=0, p_end=wb.mask_groups[0][1],
                d_const_tokens=d_const, tis_cap=tis_cap, beta_kl=beta_kl,
                kl_mode=kl_mode, loss_type=loss_type, teacher_model=teacher_model,
                microbatch_draws=mb_draws, pad_token_id=pad_id, skip_zero_advantage=True,
            )
            cache.clear()
            opt.step()
            moved = max(float((p.detach() - b).abs().max().item()) for p, b in zip(read_params, read_before))
            step1_ok = moved > 0.0 or (loss_type != 'forward-kl-distill' and not any(abs(a) > 0 for a in wb.advantages))
        finally:
            rm.set_gate(model, None)

        # Cached vs forced deterministic gate parity on val rows.
        val_rows = [self.val_pool_windows[0][:int(q['cached_vs_forced_rows'])]]
        val_ref = rgrpo.precompute_base_log_probs(model, val_rows, pad_token_id=pad_id, batch_size=4)
        e_cached = rgrpo.evaluate_tis_surrogate(
            model, val_rows, val_ref, tis_cap=tis_cap, pad_token_id=pad_id, batch_size=4, deterministic_masks=True
        )
        mods = rm.modules(model)
        forced = {
            m.layer: hc.deterministic_gate(m.rewire_log_alpha, gamma=float(hc_cfg['gamma']), zeta=float(hc_cfg['zeta']))
            for m in mods
        }
        rm.set_gate(model, lambda layer, log_alpha, tbl=forced: tbl[layer])
        e_forced = rgrpo.evaluate_tis_surrogate(
            model, val_rows, val_ref, tis_cap=tis_cap, pad_token_id=pad_id, batch_size=4, deterministic_masks=False
        )
        rm.set_gate(model, None)
        cached_ok = abs(float(e_cached['tis_surrogate']) - float(e_forced['tis_surrogate'])) <= float(q['cached_vs_forced_abs_max'])

        return {
            'zero_update': bool(zero_ok and init_eval['tis_surrogate'] == init_eval['tis_surrogate']),
            'recompute': bool(recompute_ok),
            'batched_vs_singleton': bool(batched_ok),
            'step1_push': bool(step1_ok),
            'cached_vs_forced': bool(cached_ok),
        }

    def check_disposable_and_reload(self) -> dict[str, bool]:
        first_arm = next(iter(self.arm_plans))
        base_plan = json.loads(json.dumps(self.arm_plans[first_arm]))
        q = self.record['qualification']
        disp_steps = int(q['disposable_steps'])
        disp_plan = dict(base_plan)
        disp_plan['settings'] = dict(base_plan['settings'])
        disp_plan['settings'].pop('circuit_breaker', None)
        disp_plan['settings']['training'] = dict(
            base_plan['settings']['training'],
            steps=disp_steps,
            warmup_steps=1,
            freeze_after_step=disp_steps,
        )
        disp_plan['steps'] = [dict(s, masks='trainable') for s in base_plan['steps'][:disp_steps]]
        disp_plan['checkpoints'] = [0, disp_steps]
        disp_plan['validation_steps'] = [0, disp_steps]
        disp_plan['gate_snapshot_steps'] = [0, disp_steps]
        disp_plan['settle_steps'] = []
        disp_plan['plan_sha256'] = sp.plan_sha256(disp_plan)

        loss_type = str(self.record['objective'].get('loss_type', 'one-sided-tis-cispo'))
        teacher_model = (
            _load_causal_policy(
                self.record['inputs']['model_dir'],
                self.record['inputs']['offline_grpo_adapter'],
                device=str(self.backend.device),
            )
            if loss_type == 'forward-kl-distill'
            else None
        )

        pad_id = self._pad_id()
        d_const = float(self.pool_meta['d_const_tokens'])
        exp_sha = self.base_hash_fn()
        exec_kind = 'cpu-fixture' if self.cpu_test_mode else 'real-cuda'
        grad_ckpt = not self.cpu_test_mode
        limit = self._model_context_limit()
        code_commit = self.record['code_commit']
        rt_sha = _hash(self.backend.runtime())

        runs = []
        for idx in range(2):
            rdir = self.local_root / '_qual_disposable' / f'run_{idx}'
            if rdir.exists():
                shutil.rmtree(rdir)
            model = self._fresh_rewired_model(rank=1, seed=base_plan['seed'])
            ref_lp = rgrpo.precompute_base_log_probs(model, self.pool_windows, pad_token_id=pad_id, batch_size=4)
            step_ids = [s['ids'] for s in disp_plan['steps']]
            src = rgrpo.OfflinePoolWindowSource(
                self.pool_windows,
                step_ids,
                ref_lp,
                prompts_per_mask=int(self.record['data']['prompts_per_mask']),
            )
            rckpt.run_arm(
                rdir,
                disp_plan,
                model_factory=lambda m=model: m,
                train=lambda m, p, sink, out=rdir, ws=src: rgrpo.train_rewire_grpo(
                    m,
                    ws,
                    out,
                    plan=p,
                    d_const_tokens=d_const,
                    sink=sink,
                    pad_token_id=pad_id,
                    model_context_limit=limit,
                    expected_base_sha256=exp_sha,
                    execution_kind=exec_kind,
                    gradient_checkpointing=grad_ckpt,
                    teacher_model=teacher_model,
                    circuit_breaker={},
                ),
                runtime_sha256=rt_sha,
                code_commit=code_commit,
            )
            runs.append(rdir)

        repro_ok = (runs[0] / 'logs' / 'steps.jsonl').read_bytes() == (runs[1] / 'logs' / 'steps.jsonl').read_bytes()

        # Verify checkpoint reload on final step.
        reload_model = self._fresh_rewired_model(rank=1, seed=999)
        ckpt_dir = rckpt.checkpoint_dir(runs[0], disp_steps)
        rckpt.load_into(reload_model, ckpt_dir, disp_plan, runtime_sha256=rt_sha, code_commit=code_commit)
        verified_arm = rckpt.verify_arm(runs[0], disp_plan, runtime_sha256=rt_sha, code_commit=code_commit)
        reload_ok = bool(verified_arm) and ckpt_dir.is_dir()

        for rdir in runs:
            shutil.rmtree(rdir, ignore_errors=True)
        return {
            'disposable_run': True,
            'restart_reproduces': bool(repro_ok),
            'checkpoint_reload': bool(reload_ok),
        }

    def run(self, out_dir: Path) -> dict[str, Any]:
        disk_ok, prec_ok = self.check_disk_and_precision()
        core_checks = self.check_zero_update_recompute_batched_and_step1()
        disp_checks = self.check_disposable_and_reload()
        checks = {
            'disk': disk_ok,
            'precision': prec_ok,
            **core_checks,
            **disp_checks,
        }
        receipt = {
            'checks': checks,
            'review_flags': [],
            'arms': list(self.record['arms']),
            'pool_meta': self.pool_meta,
            'identity': self.backend.runtime(),
        }
        au.seal_run(out_dir, {'receipt.json': receipt})
        return {
            'checks': checks,
            'review_flags': [],
            'arms': list(self.record['arms']),
            'outputs': [str(out_dir.relative_to(self.local_root))],
        }


# --- Full Stage Pipeline & Chain Builder ------------------------------------------------------------

def _adapt_plan_for_local_model(plan: dict[str, Any], model_dir: str | Path) -> dict[str, Any]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    intermediate = int(cfg.intermediate_size)
    cur = plan['settings']['model']
    if (layers, hidden, intermediate) == (int(cur['layers']), int(cur['hidden']), int(cur['intermediate'])):
        return plan
    adapted = json.loads(json.dumps(plan))
    adapted['settings']['model']['layers'] = layers
    adapted['settings']['model']['hidden'] = hidden
    adapted['settings']['model']['intermediate'] = intermediate
    adapted['read_init_seeds'] = [int(adapted['seed']) + layer for layer in range(layers)]
    adapted['trainable_parameters'] = {
        'reads': sp.read_parameters(adapted['rank'], layers=layers, hidden=hidden, intermediate=intermediate),
        'log_alpha': layers * intermediate,
    }
    adapted['checkpoint_bytes'] = sp.checkpoint_bytes(
        adapted['rank'], layers=layers, hidden=hidden, intermediate=intermediate
    )
    adapted['plan_sha256'] = sp.plan_sha256(adapted)
    return adapted


def _decode_fn(model_dir: str | Path) -> Callable[[Sequence[int]], str]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return lambda ids: tok.decode(list(ids), skip_special_tokens=True)


def _encode_fn(model_dir: str | Path) -> Callable[[str], list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return lambda prompt: [int(t) for t in tok(str(prompt), add_special_tokens=False)['input_ids']]


def load_offgrpo_inputs(
    record: Mapping[str, Any],
    *,
    cpu_test_mode: bool = False,
    encode: Callable[[str], Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Load and verify Offline-GRPO pool, val128 pool, bundle, dense adapter, and frozen arm plans."""
    inputs = record['inputs']
    artifact_root = Path(inputs['artifact_root'])
    bundle = _load_bundle_for_record(record)
    is_prod = record['mode'] == 'production'

    pool_dir = Path(inputs['offline_pool_dir'])
    pool_windows, pool_meta = ogp.load_verified_offline_pool(
        pool_dir,
        require_full_512=bool(is_prod or int(record['data']['total_questions']) == 512),
    )

    expected_val_ids: list[str] | None = None
    expected_prompt_ids: dict[str, list[int]] | None = None
    if is_prod:
        gold_val_items = rb.check_validation(
            bundle, artifact_root, questions=record['evaluation']['validation']['questions']
        )
        expected_val_ids = [str(i['id']) for i in gold_val_items]
        expected_prompt_ids = {
            str(i['id']): gen_pool.extract_prompt_token_ids(i) for i in gold_val_items
        }
    else:
        val_entry = next((e for e in bundle.get('files', []) if e.get('role') == 'validation:items'), None)
        if val_entry is not None:
            vitems = json.loads((artifact_root / val_entry['path']).read_text(encoding='utf-8'))
            if vitems and all(('prompt_token_ids' in r or 'input_ids' in r) for r in vitems):
                expected_val_ids = [str(r['id']) for r in vitems]
                expected_prompt_ids = {str(r['id']): gen_pool.extract_prompt_token_ids(r) for r in vitems}

    val_pool_path = Path(inputs['val128_grpo_pool'])
    val_pool = load_val128_grpo_pool(
        val_pool_path,
        expected_ids=expected_val_ids,
        expected_prompt_ids=expected_prompt_ids,
        require_qualified_recipe=True,
        require_prod_recipe=is_prod,
    )
    val_questions = {
        str(item['id']): {'prompt_ids': list(item['input_ids']), 'gold': str(item['gold'])}
        for item in val_pool['windows']
    }
    val_question_ids = [str(item['id']) for item in val_pool['windows']]

    dense_dir = Path(inputs['offline_grpo_adapter'])
    if not dense_dir.exists():
        raise LaunchRefused(f'offline_grpo_adapter does not exist: {dense_dir}')
    if is_prod:
        wpath = dense_dir / 'adapter_model.safetensors'
        if not wpath.is_file() or file_hash(wpath) != ogp.OFFLINE_GRPO_ADAPTER_WEIGHTS_SHA256:
            raise LaunchRefused(
                f'{wpath}: SHA-256 differs from pinned {ogp.OFFLINE_GRPO_ADAPTER_WEIGHTS_SHA256}'
            )

    cohort150_questions = None
    cohort150_question_ids = None
    if is_prod:
        c150_items = rb.check_cohort150(bundle, artifact_root)
        enc = encode or _encode_fn(inputs['model_dir'])
        cohort150_questions, cohort150_question_ids = rl.cohort150_questions(c150_items, enc)

    extra_sha = {
        'val128_grpo_pool_file_sha256': val_pool['file_sha256'],
        'val128_grpo_pool_sha256': val_pool['pool_sha256'],
        'offline_grpo_adapter_sha256': base_hash_once_dir(dense_dir),
        'headroom_summary': str(record['routing']['headroom_summary']),
    }
    arm_plans = {}
    for arm in record['arms']:
        p = ogp.plan_from_pool(dict(record), arm, pool_windows, pool_meta=pool_meta, extra_inputs_sha256=extra_sha)
        if cpu_test_mode:
            p = _adapt_plan_for_local_model(p, record['inputs']['model_dir'])
        arm_plans[arm] = p
    return {
        'bundle': bundle,
        'pool_windows': pool_windows,
        'pool_meta': pool_meta,
        'val_pool': val_pool,
        'val_questions': val_questions,
        'val_question_ids': val_question_ids,
        'dense_dir': dense_dir,
        'cohort150_questions': cohort150_questions,
        'cohort150_question_ids': cohort150_question_ids,
        'arm_plans': arm_plans,
    }


class _CPUTestBackend:
    """CPU-only stand-in for ``RewireBackend`` when ``peft``/CUDA ``fp32_precision`` are absent locally."""

    def __init__(self, record: Mapping[str, Any], volume_root: str | Path, *, probes: Mapping[str, Any] | None = None) -> None:
        from transformers import AutoTokenizer

        self.record = dict(record)
        self.volume_root = Path(volume_root)
        self.device = 'cpu'
        self.probes = dict(probes or {})
        torch.set_float32_matmul_precision('highest')
        self._tokenizer = AutoTokenizer.from_pretrained(str(record['inputs']['model_dir']), local_files_only=True)

    def precision_problems(self) -> list[str]:
        return []

    def runtime(self) -> dict[str, Any]:
        import transformers

        return {
            'torch': torch.__version__,
            'transformers': transformers.__version__,
            'peft': None,
            'python': sys.version.split()[0],
            'dtype': 'float32',
            'attention': 'eager',
            'device': 'cpu',
            'matmul_precision': torch.get_float32_matmul_precision(),
        }

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=True)


def _verify_train_headroom_binding(
    *,
    mode: str,
    lambda_regime: str,
    plan_lambda: float,
    factor: float,
    headroom: Mapping[str, Any],
    expected_pool_file_sha256: str,
    lambda_scale: float = 1.0,
) -> None:
    """Verify training lambda and Stage-1 headroom calibration agree on the exact same validation pool."""
    if headroom.get('val128_pool_file_sha256') != expected_pool_file_sha256:
        raise LaunchRefused(
            f'headroom val128_pool_file_sha256 {headroom.get("val128_pool_file_sha256")!r} != '
            f'record val128_grpo_pool {expected_pool_file_sha256!r}'
        )
    if mode != 'production' or lambda_regime == 'distill-explicit':
        return
    lam_scaled = float(headroom['lambda_scaled']) * float(lambda_scale)
    if lambda_regime == 'scaled':
        expected_lam = lam_scaled
    elif lambda_regime == 'run-b1-lower':
        expected_lam = lam_scaled / float(factor)
    elif lambda_regime == 'run-b2-higher':
        expected_lam = lam_scaled * float(factor)
    else:
        raise LaunchRefused(f'unexpected lambda_regime {lambda_regime!r}')
    if not math.isclose(float(plan_lambda), expected_lam, rel_tol=1e-9, abs_tol=1e-12):
        raise LaunchRefused(
            f'sealed l0_lambda={plan_lambda} disagrees with Stage-1 headroom {lambda_regime} '
            f'expected_lambda={expected_lam}'
        )


def build_chain(
    record: Mapping[str, Any],
    *,
    local_root: str | Path,
    volume_root: str | Path,
    pod_id: str | None = None,
    current_pod: str | None = None,
    only_arm: str | None = None,
    gate_receipt: Mapping[str, Any] | str | Path | None = None,
    scout_arm_dir: str | Path | None = None,
    headroom_summary: str | Path | None = None,
    reuse_references: str | Path | None = None,
    reuse_qualification: str | Path | None = None,
    stop_pod: bool = False,
    cpu_test_mode: bool = False,
    exporter: Any = None,
    runner: Any = None,
    volume_identity: str | None = None,
) -> cc.Chain:
    """Build the complete ``c_attribution_chain.Chain`` for Offline GRPO sparse rewiring."""
    local = Path(local_root)
    volume = Path(volume_root)

    device = 'cpu' if cpu_test_mode else 'cuda'
    backend: Any = (
        _CPUTestBackend(dict(record), volume)
        if cpu_test_mode
        else rc.RewireBackend(dict(record), volume, device=device)
    )
    data = load_offgrpo_inputs(
        record,
        cpu_test_mode=cpu_test_mode,
        encode=getattr(backend, 'encode', None),
    )
    arms = resolve_production_arms(
        record,
        data=data,
        only_arm=only_arm,
        gate_receipt=gate_receipt,
        scout_arm_dir=scout_arm_dir,
        headroom_summary=headroom_summary,
    )
    scoped_only = arms[0] if len(arms) == 1 and len(record['arms']) > 1 else only_arm
    crec = chain_record(dict(record), only_arm=scoped_only)

    pad_id = _resolve_pad_token_id(record['inputs']['model_dir'], record['evaluation']['eos_token_id'])
    eos_id = int(record['evaluation']['eos_token_id'])
    decode = _decode_fn(record['inputs']['model_dir'])
    from transformers import AutoConfig
    model_cfg = AutoConfig.from_pretrained(str(record['inputs']['model_dir']), local_files_only=True)
    ctx_limit = int(getattr(model_cfg, 'max_position_embeddings', 32768))
    rt_sha = _hash(backend.runtime())
    code_commit = str(record['code_commit'])
    base_hash_fn = frozen_base_hash_once(
        backend,
        model_dir=record['inputs']['model_dir'],
        verify_bundle=(not cpu_test_mode and hasattr(backend, 'bundle')),
    )
    exec_kind = 'cpu-fixture' if cpu_test_mode else 'real-cuda'
    grad_ckpt = not cpu_test_mode

    stage_order = ['preflight', 'qualification', 'references']
    for arm in arms:
        stage_order.extend([f'train:{arm}', f'eval:{arm}'])

    stages: dict[str, Callable[[Any], dict[str, Any]]] = {}

    def _preflight(ctx: Any) -> dict[str, Any]:
        probs = backend.precision_problems()
        if probs:
            raise LaunchRefused(f'precision check failed: {probs}')
        identity = {
            'runtime': backend.runtime(),
            'base_model_sha256': base_hash_fn(),
            'pool_handoff_sha256': data['pool_meta']['handoff_sha256'],
            'pool_windows_sha256': data['pool_meta']['windows_sha256'],
            'val128_pool_file_sha256': data['val_pool']['file_sha256'],
            'dense_adapter_sha256': base_hash_once_dir(data['dense_dir']),
            'code_commit': code_commit,
            'executable_sha256': str(record['executable_sha256']),
        }
        attempt_rel = f'{rc.PREFLIGHT_DIR}/{ctx.attempt}'
        pre_dir = local / attempt_rel
        au.seal_run(
            pre_dir,
            {
                'preflight.json': {
                    'ok': True,
                    'identity': identity,
                    'pool_meta': data['pool_meta'],
                    'val_pool_sha256': data['val_pool']['pool_sha256'],
                    'arms': arms,
                }
            },
        )
        return {'ok': True, 'identity': identity, 'outputs': [attempt_rel]}

    def _qualification(ctx: Any) -> dict[str, Any]:
        del ctx
        if reuse_qualification is not None:
            src_q = Path(reuse_qualification)
            src_json = src_q / 'receipt.json' if src_q.is_dir() else src_q
            if not src_json.is_file():
                raise LaunchRefused(f'reuse_qualification missing receipt.json: {src_json}')
            receipt = json.loads(src_json.read_text(encoding='utf-8'))
            checks = dict(receipt.get('checks') or {})
            if not checks or not all(v is True for v in checks.values()):
                raise LaunchRefused(f'reuse_qualification receipt has failed/empty checks: {checks}')
            if receipt.get('review_flags'):
                raise LaunchRefused(f'reuse_qualification receipt has review_flags: {receipt["review_flags"]}')
            rmeta = receipt.get('pool_meta') or {}
            if (rmeta.get('handoff_sha256') != data['pool_meta']['handoff_sha256']
                    or rmeta.get('windows_sha256') != data['pool_meta']['windows_sha256']):
                raise LaunchRefused('reuse_qualification pool_meta hashes disagree with current offline pool')
            missing_arms = sorted(set(record['arms']) - set(receipt.get('arms') or []))
            if missing_arms:
                raise LaunchRefused(f'reuse_qualification receipt missing arms: {missing_arms}')
            probs = backend.precision_problems()
            if probs:
                raise LaunchRefused(f'reuse_qualification refused: current runtime precision check failed: {probs}')
            reused_receipt = dict(receipt, reused_from=str(src_json.resolve()), arms=list(record['arms']))
            out_q = local / rc.QUALIFICATION_DIR
            au.seal_run(out_q, {'receipt.json': reused_receipt})
            return {
                'checks': checks,
                'review_flags': [],
                'arms': list(record['arms']),
                'reused_from': str(src_json.resolve()),
                'outputs': [rc.QUALIFICATION_DIR],
            }
        qual = OffGRPOQualification(
            record=record,
            backend=backend,
            pool_windows=data['pool_windows'],
            pool_meta=data['pool_meta'],
            val_pool_windows=[data['val_pool']['windows']],
            arm_plans=data['arm_plans'],
            local_root=local,
            base_hash_fn=base_hash_fn,
            cpu_test_mode=cpu_test_mode,
        )
        return qual.run(local / rc.QUALIFICATION_DIR)

    def _references(ctx: Any) -> dict[str, Any]:
        del ctx
        ref_dir = references_dir(local)
        if reuse_references is not None:
            src_ref = Path(reuse_references)
            src_json = src_ref / 'offline_grpo_headroom.json' if src_ref.is_dir() else src_ref
            if not src_json.is_file():
                raise LaunchRefused(f'reuse_references missing offline_grpo_headroom.json: {src_json}')
            summary = verify_headroom_summary(
                src_json,
                expected_pool_sha256=data['val_pool']['file_sha256'],
            )
            exp_base = base_hash_once_dir(record['inputs']['model_dir'])
            if summary.get('base_model_sha256') != exp_base:
                raise LaunchRefused(
                    f'reuse_references base_model_sha256 {summary.get("base_model_sha256")!r} != {exp_base!r}'
                )
            exp_dense = base_hash_once_dir(data['dense_dir'])
            if summary.get('dense_adapter_sha256') != exp_dense:
                raise LaunchRefused(
                    f'reuse_references dense_adapter_sha256 {summary.get("dense_adapter_sha256")!r} != {exp_dense!r}'
                )
            if not math.isclose(float(summary.get('tis_cap', -1.0)), float(record['objective']['tis_cap']), rel_tol=1e-9, abs_tol=1e-12):
                raise LaunchRefused(
                    f'reuse_references tis_cap {summary.get("tis_cap")!r} != {record["objective"]["tis_cap"]!r}'
                )
            au.seal_run(ref_dir, {'offline_grpo_headroom.json': summary})
            src_greedy = src_json.parent.parent / 'reference_greedy'
            dst_greedy = ref_dir.parent / 'reference_greedy'
            if src_greedy.is_dir():
                for fp in sorted(src_greedy.rglob('*')):
                    if fp.is_file():
                        rel = fp.relative_to(src_greedy)
                        dst = dst_greedy / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(fp, dst)
            return {
                'summary_sha256': summary['summary_sha256'],
                'lambda_scaled': summary['lambda_scaled'],
                'reused_from': str(src_json.resolve()),
                'outputs': [rc.REFERENCES_DIR],
            }
        summary = evaluate_offgrpo_references(
            base_model_dir=record['inputs']['model_dir'],
            dense_adapter_dir=data['dense_dir'],
            val128_pool_path=record['inputs']['val128_grpo_pool'],
            out_dir=ref_dir,
            tis_cap=float(record['objective']['tis_cap']),
            batch_size=int(record['evaluation']['batch_size']),
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            device=device,
            val_questions=data['val_questions'],
            val_question_ids=data['val_question_ids'],
            cohort150_questions=data['cohort150_questions'],
            cohort150_question_ids=data['cohort150_question_ids'],
            cap=int(record['evaluation']['cap']),
            mode=str(record['mode']),
            final_step=int(record['training']['steps']),
            use_child_process=(not cpu_test_mode),
        )
        return {'summary_sha256': summary['summary_sha256'], 'lambda_scaled': summary['lambda_scaled'], 'outputs': [rc.REFERENCES_DIR]}

    def _make_train(arm_name: str) -> Callable[[Any], dict[str, Any]]:
        def _train(ctx: Any) -> dict[str, Any]:
            from transformers import AutoModelForCausalLM

            plan = dict(data['arm_plans'][arm_name])
            arm_dir = _arm_dir(local, arm_name)
            arm_dir.mkdir(parents=True, exist_ok=True)
            headroom_path = references_dir(local) / 'offline_grpo_headroom.json'
            headroom = verify_headroom_summary(
                headroom_path,
                expected_pool_sha256=data['val_pool']['file_sha256'],
            )
            _verify_train_headroom_binding(
                mode=str(record['mode']),
                lambda_regime=str(record['objective']['lambda_regime']),
                plan_lambda=float(plan['settings']['objective']['l0_lambda']),
                factor=float(record['objective']['conditional_lambda_factor']),
                headroom=headroom,
                expected_pool_file_sha256=data['val_pool']['file_sha256'],
                lambda_scale=float(record['objective'].get('lambda_scale', 1.0)),
            )

            model = AutoModelForCausalLM.from_pretrained(
                record['inputs']['model_dir'],
                local_files_only=True,
                torch_dtype=torch.float32,
                attn_implementation='eager',
            ).to(device)
            hc_cfg = record['hard_concrete']
            rm.install(model, rank=int(plan['rank']), seed=int(plan['seed']), mask_init=float(hc_cfg['log_alpha_init']))

            loss_type = str(record['objective'].get('loss_type', 'one-sided-tis-cispo'))
            kl_mode = str(record['objective'].get('kl_mode', 'k3'))
            teacher_model = (
                _load_causal_policy(record['inputs']['model_dir'], data['dense_dir'], device=device)
                if loss_type == 'forward-kl-distill'
                else None
            )

            ref_lp = rgrpo.precompute_base_log_probs(
                model, data['pool_windows'], pad_token_id=pad_id, batch_size=int(record['evaluation']['batch_size'])
            )
            val_ref_lp = rgrpo.precompute_base_log_probs(
                model, [data['val_pool']['windows']], pad_token_id=pad_id, batch_size=int(record['evaluation']['batch_size'])
            )
            step_ids = [s['ids'] for s in plan['steps']]
            win_source = rgrpo.OfflinePoolWindowSource(
                data['pool_windows'],
                step_ids,
                ref_lp,
                prompts_per_mask=int(record['data']['prompts_per_mask']),
            )

            want_exact_val_kl = kl_mode.startswith('exact_') or loss_type == 'forward-kl-distill'

            def _val_fn(mdl: Any, step: int) -> dict[str, Any]:
                del step
                res = rgrpo.evaluate_tis_surrogate(
                    mdl,
                    [data['val_pool']['windows']],
                    val_ref_lp,
                    tis_cap=float(record['objective']['tis_cap']),
                    pad_token_id=pad_id,
                    batch_size=int(record['evaluation']['batch_size']),
                    deterministic_masks=True,
                    compute_exact_kl=want_exact_val_kl,
                )
                out_v: dict[str, Any] = {
                    'tis_surrogate': float(res['tis_surrogate']),
                    'kl_k3': float(res['kl_k3']),
                }
                if 'exact_kl_reverse' in res:
                    out_v['exact_kl_reverse'] = float(res['exact_kl_reverse'])
                    out_v['exact_kl_forward'] = float(res['exact_kl_forward'])
                return out_v

            cb_cfg = dict(record.get('circuit_breaker') or {})
            greedy_probe_fn = None
            if cb_cfg and int(cb_cfg.get('greedy_probe_every', 0) or 0) > 0:
                n_probe = min(int(cb_cfg['greedy_probe_questions']), len(data['val_question_ids']))
                probe_ids = list(data['val_question_ids'][:n_probe])
                probe_qs = {qid: data['val_questions'][qid] for qid in probe_ids}

                def _greedy_probe(mdl: Any, step: int) -> dict[str, Any]:
                    gv = reval.evaluate_greedy(
                        mdl,
                        probe_qs,
                        probe_ids,
                        arm_dir / 'probes' / f'step-{step}',
                        arm=arm_name,
                        step=step,
                        cohort='gsm8k-train-val128',
                        decode=decode,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        cap=int(record['evaluation']['cap']),
                        batch_size=int(record['evaluation']['batch_size']),
                        final_step=int(record['training']['steps']),
                        mode=str(record['mode']),
                    )
                    scores = gv['scores']
                    tokens_mean = scores.get('tokens_mean')
                    if tokens_mean is None:
                        tokens_mean = scores.get('mean_completion_tokens', 0.0)
                    return {
                        'accuracy': float(scores['accuracy']),
                        'tokens_mean': float(tokens_mean or 0.0),
                        'capped': int(scores.get('capped', 0) or 0),
                        'questions': len(probe_ids),
                    }

                greedy_probe_fn = _greedy_probe

            try:
                train_summary = rckpt.run_arm(
                    arm_dir,
                    plan,
                    model_factory=lambda: model,
                    train=lambda m, p, sink: rgrpo.train_rewire_grpo(
                        m,
                        win_source,
                        arm_dir,
                        plan=p,
                        d_const_tokens=float(data['pool_meta']['d_const_tokens']),
                        sink=sink,
                        teacher_model=teacher_model,
                        pad_token_id=pad_id,
                        model_context_limit=ctx_limit,
                        expected_base_sha256=base_hash_fn(),
                        execution_kind=exec_kind,
                        gradient_checkpointing=grad_ckpt,
                        val_fn=_val_fn,
                        greedy_probe_fn=greedy_probe_fn,
                        circuit_breaker=cb_cfg,
                    ),
                    runtime_sha256=rt_sha,
                    code_commit=code_commit,
                )
            except rgrpo.CircuitBreakerTripped as exc:
                cb_ev_dir = arm_dir / 'circuit_breaker_evidence'
                cb_files: dict[str, Any] = {
                    'plan.json': dict(plan),
                    'trip.json': {'arm': arm_name, 'step': exc.step, 'reason': exc.reason, 'details': exc.details},
                }
                for rel in ('logs/circuit_breaker.json', 'logs/steps.jsonl', 'logs/validation.jsonl', 'logs/greedy_probes.jsonl'):
                    p = arm_dir / rel
                    if p.is_file():
                        cb_files[rel] = p.read_bytes()
                au.seal_run(cb_ev_dir, cb_files)
                ctx.expect(str(cb_ev_dir.relative_to(local)))
                raise cc.StopBeforeProduction(str(exc)) from exc

            final_step = int(record['training']['steps'])
            (arm_dir / 'plan.json').write_bytes(au._encode(plan))
            final_surv_path = arm_dir / 'masks' / f'step-{final_step}' / f'{final_step}.json'
            shutil.copyfile(final_surv_path, arm_dir / 'survivors.json')
            surv_data = json.loads(final_surv_path.read_text(encoding='utf-8'))
            survivors_n = int(surv_data['counts']['total']['binary_survivors'])

            receipt = check_scout_gate(
                arm_dir,
                expected_plan=plan,
                require_exact_plan_sha=True,
                expected_final_step=final_step,
                expected_inputs_sha256=plan.get('inputs'),
                expected_code_commit=code_commit,
                expected_executable_sha256=plan.get('executable_sha256'),
                min_survivors=int(record['objective']['survivor_min']),
                max_survivors=int(record['objective']['survivor_max']),
                factor=float(record['objective']['conditional_lambda_factor']),
                summary_sha256=headroom['summary_sha256'],
                run_id=crec['run_id'],
                write_receipt=arm_dir / 'gate_receipt.json',
            )
            survivors_n = int(receipt['survivor_count'])

            ev_dir = arm_dir / rc.ARM_EVIDENCE_DIR
            ev_files: dict[str, Any] = {'plan.json': dict(plan)}
            arm_seal = arm_dir / rckpt.ARM_SEAL
            if not arm_seal.is_file():
                raise ValueError(f'{arm_seal} is missing; cannot seal arm evidence')
            ev_files[rckpt.ARM_SEAL] = arm_seal.read_bytes()
            for rel in ('logs/steps.jsonl', 'logs/validation.jsonl', 'logs/settle.jsonl', 'logs/events.jsonl', 'hardening.json'):
                p = arm_dir / rel
                if p.is_file():
                    ev_files[rel] = p.read_bytes()
            trace_dir = arm_dir / 'masks' / 'trace'
            if trace_dir.is_dir():
                for npz in sorted(trace_dir.glob('*.npz')):
                    ev_files[f'masks/trace/{npz.name}'] = npz.read_bytes()
            ev_files['survivors.json'] = (arm_dir / 'survivors.json').read_bytes()
            ev_files['gate_receipt.json'] = (arm_dir / 'gate_receipt.json').read_bytes()
            ev_files['train_summary.json'] = train_summary
            au.seal_run(ev_dir, ev_files)
            return {
                'arm': arm_name,
                'binary_survivors': survivors_n,
                'gate_decision': receipt['decision'],
                'outputs': [str(ev_dir.relative_to(local))],
            }

        return _train

    def _make_eval(arm_name: str) -> Callable[[Any], dict[str, Any]]:
        def _eval(ctx: Any) -> dict[str, Any]:
            del ctx
            from transformers import AutoModelForCausalLM

            plan = dict(data['arm_plans'][arm_name])
            arm_dir = _arm_dir(local, arm_name)
            final_step = int(record['training']['steps'])
            ckpt_dir = rckpt.checkpoint_dir(arm_dir, final_step)

            model = AutoModelForCausalLM.from_pretrained(
                record['inputs']['model_dir'],
                local_files_only=True,
                torch_dtype=torch.float32,
                attn_implementation='eager',
            ).to(device)
            rm.install(
                model,
                rank=int(plan['rank']),
                seed=int(plan['seed']),
                mask_init=float(record['hard_concrete']['log_alpha_init']),
            )
            rckpt.load_into(model, ckpt_dir, plan, runtime_sha256=rt_sha, code_commit=code_commit)

            val_ref_lp = rgrpo.precompute_base_log_probs(
                model, [data['val_pool']['windows']], pad_token_id=pad_id, batch_size=int(record['evaluation']['batch_size'])
            )
            val_tis = rgrpo.evaluate_tis_surrogate(
                model,
                [data['val_pool']['windows']],
                val_ref_lp,
                tis_cap=float(record['objective']['tis_cap']),
                pad_token_id=pad_id,
                batch_size=int(record['evaluation']['batch_size']),
                deterministic_masks=True,
            )

            eval_out_dir = arm_dir / 'eval'
            greedy_val = reval.evaluate_greedy(
                model,
                data['val_questions'],
                data['val_question_ids'],
                eval_out_dir / 'greedy-val',
                arm=arm_name,
                step=final_step,
                cohort='gsm8k-train-val128',
                decode=decode,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                cap=int(record['evaluation']['cap']),
                batch_size=int(record['evaluation']['batch_size']),
                final_step=final_step,
                mode=str(record['mode']),
            )
            summary_payload: dict[str, Any] = {
                'arm': arm_name,
                'final_step': final_step,
                'val_tis_surrogate': float(val_tis['tis_surrogate']),
                'val_kl_k3': float(val_tis['kl_k3']),
                'val_accuracy': greedy_val['scores']['accuracy'],
            }
            outputs = [str((eval_out_dir / 'greedy-val').relative_to(local))]
            if record['mode'] == 'production' and data['cohort150_questions'] is not None:
                c150 = reval.evaluate_greedy(
                    model,
                    data['cohort150_questions'],
                    data['cohort150_question_ids'],
                    eval_out_dir / 'greedy-cohort150',
                    arm=arm_name,
                    step=final_step,
                    cohort=reval.COHORT150_NAME,
                    decode=decode,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    cap=int(record['evaluation']['cap']),
                    batch_size=int(record['evaluation']['batch_size']),
                    final_step=final_step,
                    mode=str(record['mode']),
                )
                summary_payload['cohort150_accuracy'] = c150['scores']['accuracy']
                outputs.append(str((eval_out_dir / 'greedy-cohort150').relative_to(local)))

            eval_summary_dir = eval_out_dir / 'summary'
            au.seal_run(eval_summary_dir, {'eval_summary.json': summary_payload})
            outputs.append(str(eval_summary_dir.relative_to(local)))
            return {**summary_payload, 'outputs': outputs}

        return _eval

    stages['preflight'] = _preflight
    stages['qualification'] = _qualification
    stages['references'] = _references
    for arm in arms:
        stages[f'train:{arm}'] = _make_train(arm)
        stages[f'eval:{arm}'] = _make_eval(arm)

    observed_pod = current_pod if current_pod is not None else pod_id
    return cc.Chain(
        crec,
        local_root=local,
        volume=volume,
        stages=stages,
        volume_identity=volume_identity,
        current_pod=observed_pod,
        stage_order=stage_order,
        stop_pod=stop_pod,
        exporter=exporter,
        runner=runner,
    )


build = build_chain


def seal_offgrpo_draft(
    draft_path: str | Path,
    out_path: str | Path,
    *,
    artifact_root: str,
    bundle: str,
    model_dir: str,
    work_dir: str,
    val128_grpo_pool: str,
    headroom_summary: str,
    l0_lambda: float | None = None,
    beta_kl: float | None = None,
    gate_receipt: str | None = None,
    scout_arm_dir: str | None = None,
    pod_id: str | None = None,
    code_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Seal an Offline-GRPO YAML draft (v1 or Phase C v2) into a validated JSON launch record."""
    import yaml

    ident = dict(code_identity) if code_identity is not None else k2p.verified_code_identity(require_clean=True)
    raw = yaml.safe_load(Path(draft_path).read_text(encoding='utf-8'))
    is_v2 = isinstance(raw, Mapping) and raw.get('schema') == ogp.LAUNCH_SCHEMA_V2
    obj = raw.get('objective') or {}
    regime = str(obj.get('lambda_regime') or '')
    lambda_scale = float(obj.get('lambda_scale', 1.0)) if is_v2 else 1.0
    val_pool_sha = file_hash(val128_grpo_pool)
    headroom = verify_headroom_summary(headroom_summary, expected_pool_sha256=val_pool_sha)
    calibrated_lam = float(headroom['lambda_scaled']) * lambda_scale

    if regime == 'scaled':
        expected_lam = calibrated_lam
    elif regime == 'distill-explicit' and is_v2:
        if l0_lambda is None and obj.get('l0_lambda') is None:
            raise LaunchRefused('distill-explicit regime requires --l0-lambda or explicit objective.l0_lambda in draft')
        expected_lam = float(l0_lambda if l0_lambda is not None else obj['l0_lambda'])
    elif regime in ('run-b1-lower', 'run-b2-higher'):
        if not gate_receipt or gate_receipt == 'none':
            raise LaunchRefused(f'sealing regime {regime!r} requires --gate-receipt from verified scout')
        verified_gate = verify_gate_receipt(
            gate_receipt,
            expected_lambda=calibrated_lam,
            expected_summary_sha256=headroom['summary_sha256'],
            expected_min_survivors=int(obj['survivor_min']),
            expected_max_survivors=int(obj['survivor_max']),
            expected_factor=float(obj['conditional_lambda_factor']),
            expected_seed=42,
            expected_code_commit=ident['code_commit'],
            expected_executable_sha256=ident['executable_sha256'],
            scout_arm_dir=scout_arm_dir,
            headroom_summary=headroom_summary,
            require_completed_arm=True,
        )
        expected_decision = 'trigger-run-b1-lower' if regime == 'run-b1-lower' else 'trigger-run-b2-higher'
        if verified_gate['decision'] != expected_decision:
            raise LaunchRefused(
                f'gate receipt decision {verified_gate["decision"]!r} disagrees with draft regime {regime!r}'
            )
        expected_lam = float(verified_gate['next_lambda'])
    else:
        raise LaunchRefused(f'unexpected draft lambda_regime {regime!r}')

    if l0_lambda is not None and not math.isclose(float(l0_lambda), expected_lam, rel_tol=1e-9, abs_tol=1e-12):
        raise LaunchRefused(f'l0_lambda {l0_lambda} differs from calibrated/gate lambda {expected_lam}')
    resolved_lam = float(l0_lambda) if l0_lambda is not None else expected_lam

    fill: dict[str, Any] = {
        'inputs.artifact_root': artifact_root,
        'inputs.bundle': bundle,
        'inputs.model_dir': model_dir,
        'inputs.work_dir': work_dir,
        'inputs.val128_grpo_pool': val128_grpo_pool,
        'objective.l0_lambda': resolved_lam,
        'routing.headroom_summary': str(Path(headroom_summary).resolve()),
        'routing.gate_receipt': str(Path(gate_receipt).resolve()) if gate_receipt not in (None, 'none') else 'none',
    }
    if is_v2:
        if beta_kl is not None:
            fill['objective.beta_kl'] = float(beta_kl)
        elif obj.get('beta_kl') is None:
            if headroom.get('beta_kl_analytical') is not None:
                fill['objective.beta_kl'] = float(headroom['beta_kl_analytical'])
            else:
                raise LaunchRefused('v2 draft has objective.beta_kl=null; pass --beta-kl or seal against a headroom summary with beta_kl_analytical')
    return ogp.finalize_draft(
        draft_path,
        out_path,
        code_commit=ident['code_commit'],
        executable_sha256=ident['executable_sha256'],
        pod_id=pod_id,
        fill=fill,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Offline GRPO sparse rewiring chain launcher.')
    sub = parser.add_subparsers(dest='command', required=True)

    refs_p = sub.add_parser('references', help='Evaluate untuned vs dense Offline-GRPO TIS headroom and seal offline_grpo_headroom.json.')
    refs_p.add_argument('--model-dir', required=True)
    refs_p.add_argument('--dense-adapter', required=True)
    refs_p.add_argument('--val128-grpo-pool', required=True)
    refs_p.add_argument('--out-dir', required=True)
    refs_p.add_argument('--tis-cap', type=float, default=ogp.DEFAULT_TIS_CAP)
    refs_p.add_argument('--batch-size', type=int, default=8)
    refs_p.add_argument('--eos-token-id', type=int, default=151645)
    refs_p.add_argument('--device', default='cuda')

    seal = sub.add_parser('seal')
    seal.add_argument('--draft', required=True)
    seal.add_argument('--out', required=True)
    for key in ('artifact-root', 'bundle', 'model-dir', 'work-dir', 'val128-grpo-pool', 'headroom-summary'):
        seal.add_argument(f'--{key}', required=True)
    seal.add_argument('--l0-lambda', type=float, default=None)
    seal.add_argument('--beta-kl', type=float, default=None)
    seal.add_argument('--gate-receipt', default=None)
    seal.add_argument('--scout-arm-dir', default=None)

    gate_p = sub.add_parser('gate-check')
    gate_p.add_argument('--receipt', required=True)
    gate_p.add_argument('--arm', required=True)
    gate_p.add_argument('--expected-lambda', type=float, default=None)

    for name in ('run', 'precheck', 'watchdog-copy', 'paths'):
        p = sub.add_parser(name)
        p.add_argument('--local', required=True)
        p.add_argument('--volume', required=True)
        p.add_argument('--record', required=True)
        p.add_argument('--only-arm', default=None)
        if name == 'run':
            p.add_argument('--gate-receipt', default=None)
            p.add_argument('--scout-arm-dir', default=None)
            p.add_argument('--reuse-references', default=None)
            p.add_argument('--reuse-qualification', default=None)
            p.add_argument('--stop-pod', action='store_true')

    args = parser.parse_args(argv)
    if args.command == 'references':
        if str(args.device) != 'cpu':
            set_ieee_precision()
        summary = evaluate_offgrpo_references(
            base_model_dir=args.model_dir,
            dense_adapter_dir=args.dense_adapter,
            val128_pool_path=args.val128_grpo_pool,
            out_dir=args.out_dir,
            tis_cap=float(args.tis_cap),
            batch_size=int(args.batch_size),
            eos_token_id=int(args.eos_token_id),
            device=str(args.device),
            use_child_process=False,
        )
        print(json.dumps({
            'out_dir': str(Path(args.out_dir)),
            'headroom_summary': str(Path(args.out_dir) / 'offline_grpo_headroom.json'),
            'val128_pool_file_sha256': summary['val128_pool_file_sha256'],
            'j_untuned': summary['j_untuned'],
            'j_dense': summary['j_dense'],
            'delta_j_offgrpo': summary['delta_j_offgrpo'],
            'lambda_scaled': summary['lambda_scaled'],
            'dense_exact_kl_reverse': summary.get('dense_exact_kl_reverse'),
            'beta_kl_analytical': summary.get('beta_kl_analytical'),
            'summary_sha256': summary['summary_sha256'],
        }, indent=2))
        return 0

    if args.command == 'seal':
        out = seal_offgrpo_draft(
            args.draft,
            args.out,
            artifact_root=args.artifact_root,
            bundle=args.bundle,
            model_dir=args.model_dir,
            work_dir=args.work_dir,
            val128_grpo_pool=args.val128_grpo_pool,
            l0_lambda=args.l0_lambda,
            beta_kl=args.beta_kl,
            headroom_summary=args.headroom_summary,
            gate_receipt=args.gate_receipt,
            scout_arm_dir=args.scout_arm_dir,
            pod_id=os.environ.get('RUNPOD_POD_ID'),
        )
        print(out)
        return 0

    if args.command == 'gate-check':
        verified = verify_gate_receipt(args.receipt, expected_lambda=args.expected_lambda)
        authorized = resolve_arm_order(args.arm, gate_receipt=verified)
        print(json.dumps({'authorized_arm': authorized, 'decision': verified['decision']}, indent=2))
        return 0

    require_clean = args.command in ('run', 'precheck')
    ident = k2p.verified_code_identity(require_clean=require_clean)
    record = ogp.load_launch_record(
        args.record, code_commit=ident['code_commit'], executable_sha256=ident['executable_sha256']
    )
    default_only = args.only_arm
    if default_only is None and record['mode'] == 'production':
        default_only = _arm_by_seed(record, 42)
    scoped_only = default_only if (default_only is not None and len(record['arms']) > 1) else args.only_arm
    crec = chain_record(record, only_arm=scoped_only)
    root = cc.run_root(args.volume, crec['run_id'])
    if args.command == 'paths':
        print(json.dumps({
            'run_root': str(root),
            'chain_dir': str(root / cc.CHAIN_DIR),
            'stop': [' '.join(c) for c in cc.stop_commands(crec)],
            'copy_timeout': crec['timeouts_seconds']['copy'],
            'stop_timeout': crec['timeouts_seconds']['stop_attempt'],
        }))
        return 0
    if args.command == 'watchdog-copy':
        try:
            pc.observed_volume_identity(args.volume, args.local, expected=record['volume_identity'])
        except ResumeRefused as exc:
            print(f'watchdog-copy refused: {exc}', file=sys.stderr)
            return 3
        result = cc.copy_sealed(args.local, root)
        print(json.dumps(result, indent=2))
        return 0 if result['verified'] and not result['problems'] else 1
    if args.command == 'precheck':
        try:
            identity = pc.observed_volume_identity(args.volume, args.local, expected=record['volume_identity'])
            decision = cc.precheck(crec, args.volume)
        except ResumeRefused as exc:
            print(f'precheck refused: {exc}', file=sys.stderr)
            return 3
        print(json.dumps({'precheck': 'ok', 'run_id': crec['run_id'], 'volume_identity': identity, 'decision': decision['decision']}))
        return 0

    identity = pc.observed_volume_identity(args.volume, args.local, expected=record['volume_identity'])
    chain = build_chain(
        record,
        local_root=args.local,
        volume_root=args.volume,
        only_arm=args.only_arm,
        gate_receipt=args.gate_receipt,
        scout_arm_dir=args.scout_arm_dir,
        reuse_references=args.reuse_references,
        reuse_qualification=args.reuse_qualification,
        stop_pod=args.stop_pod,
        volume_identity=identity,
    )
    summary = chain.run()
    print(json.dumps({'state': summary['state'], 'backups': summary['backups']['statement'], 'stop': summary['stop']}, indent=2, default=str))
    return 0 if summary['state'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
