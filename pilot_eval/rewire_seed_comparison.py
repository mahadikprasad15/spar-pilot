"""Cross-seed comparison for Gold SFT sparse rewiring (e.g. Rank 1 Seed 42 vs Seed 43). CPU, NumPy only.

Reuses the verified loaders (``rewire_report.launch_record``, ``rewire_analysis.load_arm``) and comparison math
(``rewire_rank_comparison.compare_survivors``, ``rewire_rank_comparison.compare_paired_accuracy``,
``rewire_rank_comparison.compare_val_ce_and_hardening``, ``rewire_standalone.rank1_shared_direction_cosine``).

    python -m pilot_eval.rewire_seed_comparison \\
        --root-a $VOL/c-attribution/sparse-rewiring-production \\
        --root-b $VOL/c-attribution/sparse-rewiring-production-r1-seed43 \\
        --out $VOL/c-attribution/sparse-rewiring-production-r1-seed43/c-attribution/sparse-rewiring/analysis/seed-comparison
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pilot_eval import attribution_units as au
from pilot_eval import neuron_audit_math as nm
from pilot_eval import rewire_chain as rc
from pilot_eval import rewire_rank_comparison as rrc
from pilot_eval import rewire_standalone as rs

SCHEMA: str = 'sparse-rewiring/seed-comparison-v1'
LABELS: dict[str, str] = {
    'seed-replication': (
        'Same sparse-rewiring configuration evaluated across two seeds '
        '(K2 seed convention: data_order_base=42, read_init_base=seed, mask_noise=1000+seed).'
    ),
    'cohort150-exploratory': 'Cohort150 is evaluation only and has prior uses; accuracy comparisons are exploratory (D12).',
    'k2-lambda-caveat': (
        'Gold SR uses l0_lambda=6e-4, whereas Sampling SFT K2 two-seed Run B uses scaled l0_lambda~=1.543e-4; '
        'interpret cross-study differences in survivor counts or overlap accordingly.'
    ),
}
_EVAL_CONFIG_KEYS: tuple[str, ...] = (
    'schema',
    'cohort',
    'step',
    'exploratory',
    'question_ids',
    'pad_token_id',
    'eos_token_id',
    'cap',
    'batch_size',
    'greedy_args',
    'scorer',
)
_PREFLIGHT_INPUT_KEYS: tuple[str, ...] = (
    'model_files',
    'rows_sha256',
    'val_items_sha256',
    'val_questions_sha256',
    'cohort150_sha256',
)


def _summary_stats(values: Sequence[float]) -> dict[str, Any]:
    """Summary stats across replicated seeds: mean, min, max, half-range (for 2 seeds), and sample SD."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return {'n': 0, 'values': [], 'mean': None, 'min': None, 'max': None, 'half_range': None, 'sd': None}
    lo, hi = min(xs), max(xs)
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n >= 2 else None
    return {
        'n': n,
        'values': xs,
        'mean': mean,
        'min': lo,
        'max': hi,
        'half_range': 0.5 * (hi - lo),
        'sd': sd,
    }


def _extract_val_ce_map(arm: Mapping[str, Any]) -> dict[int, float]:
    return {int(r['step']): float(r['val_ce']) for r in arm.get('val_ce_rows', ()) if 'val_ce' in r}


def _compare_rank1_directions(arm_a: Mapping[str, Any], arm_b: Mapping[str, Any]) -> dict[str, Any] | None:
    """Per-layer sign-free |cos(a_seedA, a_seedB)| for both gate and up Rank-1 read vectors."""
    if int(arm_a['rank']) != 1 or int(arm_b['rank']) != 1:
        return None
    la = arm_a.get('learned', {}).get('a')
    lb = arm_b.get('learned', {}).get('a')
    if not la or not lb:
        return None
    norm_a = {part: {int(l): np.asarray(v, dtype=np.float64).reshape(-1) for l, v in d.items()} for part, d in la.items()}
    norm_b = {part: {int(l): np.asarray(v, dtype=np.float64).reshape(-1) for l, v in d.items()} for part, d in lb.items()}
    comp = rs.rank1_shared_direction_cosine(norm_a, norm_b)
    all_vals = [float(r['abs_cosine']) for r in comp['rows']]
    per_part: dict[str, float | None] = {}
    for part in ('gate', 'up'):
        pvals = [float(r['abs_cosine']) for r in comp['rows'] if r['part'] == part]
        per_part[part] = (sum(pvals) / len(pvals)) if pvals else None
    comp['summary'] = {
        'count': len(all_vals),
        'mean_abs_cosine': (sum(all_vals) / len(all_vals)) if all_vals else None,
        'median_abs_cosine': float(np.median(all_vals)) if all_vals else None,
        'per_part_mean': per_part,
    }
    return comp


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve_seeds(
    seed_override: Any,
    record: Mapping[str, Any] | None,
    plan: Mapping[str, Any],
) -> dict[str, int] | None:
    raw = seed_override or (record.get('seeds') if record else None) or (plan.get('settings') or {}).get('seeds')
    if not isinstance(raw, Mapping) or not raw:
        return None
    return {str(k): int(v) for k, v in raw.items()}


def _validate_replication_parity(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    *,
    final_a: int,
    final_b: int,
    seeds_meta: Mapping[str, Any] | None = None,
    roots_meta: Mapping[str, str] | None = None,
    rec_a: Mapping[str, Any] | None = None,
    rec_b: Mapping[str, Any] | None = None,
    require_cohort150: bool | None = None,
) -> tuple[dict[str, int], dict[str, int], bool]:
    """Verify two arms form a valid same-protocol cross-seed replication with required evaluations."""
    if roots_meta and roots_meta.get('seed_a') and roots_meta.get('seed_b'):
        if Path(roots_meta['seed_a']).resolve() == Path(roots_meta['seed_b']).resolve() and (
            arm_a['arm'] == arm_b['arm'] or arm_a['run_id'] == arm_b['run_id']
        ):
            raise ValueError('refusing self-comparison: seed_a and seed_b point to the same run arm')
    if arm_a['plan']['plan_sha256'] == arm_b['plan']['plan_sha256']:
        raise ValueError('refusing comparison: seed_a and seed_b share identical plan_sha256')

    sm = dict(seeds_meta or {})
    seeds_a = _resolve_seeds(sm.get('seed_a'), rec_a, arm_a['plan'])
    seeds_b = _resolve_seeds(sm.get('seed_b'), rec_b, arm_b['plan'])
    if not seeds_a or not seeds_b:
        raise ValueError('both arms must declare seeds metadata for cross-seed comparison')
    if seeds_a == seeds_b:
        raise ValueError(f'refusing comparison with identical seeds: {seeds_a}')
    if seeds_a.get('read_init_base') == seeds_b.get('read_init_base') or seeds_a.get('mask_noise') == seeds_b.get('mask_noise'):
        raise ValueError(
            f'seed replication requires distinct read_init_base and mask_noise, got {seeds_a} vs {seeds_b}'
        )
    if seeds_a.get('data_order_base') != seeds_b.get('data_order_base'):
        raise ValueError(
            f'seed replication requires matching data_order_base (K2 seed convention), got {seeds_a} vs {seeds_b}'
        )

    if rec_a is not None and rec_b is not None:
        if rec_a.get('mode') != rec_b.get('mode'):
            raise ValueError(f"seed_a and seed_b differ in launch record mode: {rec_a.get('mode')!r} vs {rec_b.get('mode')!r}")
        for key in ('model', 'data', 'training', 'objective', 'optimizer', 'hard_concrete', 'runtime', 'evaluation', 'checkpoints'):
            if rec_a.get(key) != rec_b.get(key):
                raise ValueError(f'seed_a and seed_b differ in launch record {key!r}')
        spec_a = rec_a['arms'][arm_a['arm']]
        spec_b = rec_b['arms'][arm_b['arm']]
        if int(spec_a['rank']) != int(spec_b['rank']) or float(spec_a['read_lr']) != float(spec_b['read_lr']):
            raise ValueError(f'seed_a and seed_b differ in arm rank/read_lr: {spec_a} vs {spec_b}')
        if 'inputs' in rec_a or 'inputs' in rec_b:
            in_rec_a, in_rec_b = rec_a.get('inputs') or {}, rec_b.get('inputs') or {}
            for field in ('gold_plan', 'gold_order', 'sources'):
                if in_rec_a.get(field) != in_rec_b.get(field):
                    raise ValueError(f'seed_a and seed_b differ in launch record inputs.{field}')

    set_a = arm_a['plan'].get('settings') or {}
    set_b = arm_b['plan'].get('settings') or {}
    for key in ('model', 'data', 'training', 'objective', 'hard_concrete', 'runtime', 'evaluation'):
        if key in set_a or key in set_b:
            if set_a.get(key) != set_b.get(key):
                raise ValueError(f'seed_a and seed_b differ in plan settings.{key!r}')
    if 'optimizer' in arm_a['plan'] or 'optimizer' in arm_b['plan']:
        if arm_a['plan'].get('optimizer') != arm_b['plan'].get('optimizer'):
            raise ValueError('seed_a and seed_b differ in plan optimizer')
    if 'inputs' in arm_a['plan'] or 'inputs' in arm_b['plan']:
        in_a = arm_a['plan'].get('inputs') or {}
        in_b = arm_b['plan'].get('inputs') or {}
        for field in ('training_items_sha256', 'gold_order_sha256'):
            if (field in in_a or field in in_b) and in_a.get(field) != in_b.get(field):
                raise ValueError(f'seed_a and seed_b differ in plan inputs.{field}')
    if list(arm_a['plan'].get('checkpoints', ())) != list(arm_b['plan'].get('checkpoints', ())):
        raise ValueError('seed_a and seed_b differ in planned checkpoints')
    if list(arm_a['plan'].get('cohort150_steps', ())) != list(arm_b['plan'].get('cohort150_steps', ())):
        raise ValueError('seed_a and seed_b differ in planned cohort150_steps')

    if require_cohort150 is not None:
        must_have_c150 = bool(require_cohort150)
    else:
        c150_steps_a = [int(s) for s in arm_a['plan'].get('cohort150_steps', ())]
        c150_steps_b = [int(s) for s in arm_b['plan'].get('cohort150_steps', ())]
        must_have_c150 = bool(
            (rec_a and rec_a.get('mode') == 'production')
            or (rec_b and rec_b.get('mode') == 'production')
            or final_a in c150_steps_a
            or final_b in c150_steps_b
            or c150_steps_a
            or c150_steps_b
        )

    c150_a = (arm_a.get('cohort150') or {}).get(final_a)
    c150_b = (arm_b.get('cohort150') or {}).get(final_b)
    if must_have_c150:
        if not c150_a or not c150_b:
            missing = [name for name, val in (('seed_a', c150_a), ('seed_b', c150_b)) if not val]
            raise ValueError(f'missing required sealed final cohort150 evaluation at step {final_a} for {missing}')
    elif bool(arm_a.get('cohort150')) != bool(arm_b.get('cohort150')):
        raise ValueError('cohort150 evaluation present on only one arm')

    return seeds_a, seeds_b, bool(c150_a and c150_b)


def _load_verified_eval_meta(unit_dir: Path) -> dict[str, Any]:
    """Verify a sealed greedy-eval unit directory and return its config plus SHA-256 digests."""
    au.verify_run(unit_dir)
    cfg = json.loads((unit_dir / 'config.json').read_text(encoding='utf-8'))
    complete = json.loads((unit_dir / 'complete.json').read_text(encoding='utf-8'))
    files = complete.get('files') or {}
    return {
        'config': cfg,
        'config_sha256': files.get('config.json'),
        'responses_sha256': files.get('responses.jsonl'),
    }


def _load_preflight_identity(root: Path) -> dict[str, Any] | None:
    """Verify and return the sealed preflight identity block from a run root, if present."""
    base = root / rc.PREFLIGHT_DIR
    if not base.is_dir():
        return None
    attempts = sorted(p for p in base.iterdir() if p.is_dir() and (p / 'preflight.json').is_file())
    if attempts:
        unit = attempts[-1]
    elif (base / 'preflight.json').is_file():
        unit = base
    else:
        return None
    au.verify_run(unit)
    receipt = json.loads((unit / 'preflight.json').read_text(encoding='utf-8'))
    ident = receipt.get('identity')
    return dict(ident) if isinstance(ident, Mapping) else None


def _validate_eval_parity(
    cohort_name: str,
    resp_a: Mapping[str, Mapping[str, Any]],
    resp_b: Mapping[str, Mapping[str, Any]],
    question_ids: Sequence[str],
    *,
    final_step: int,
    meta_a: Mapping[str, Any] | None,
    meta_b: Mapping[str, Any] | None,
    require_gold: bool,
) -> None:
    """Verify both arms evaluated the same gold answers and identical greedy-eval protocol."""
    for qid in question_ids:
        row_a, row_b = resp_a[qid], resp_b[qid]
        has_ga, has_gb = 'gold' in row_a, 'gold' in row_b
        if require_gold and (not has_ga or not has_gb):
            raise ValueError(f"{cohort_name} question {qid!r} missing required 'gold' answer")
        if has_ga != has_gb:
            raise ValueError(f"{cohort_name} question {qid!r} 'gold' presence differs between seed_a and seed_b")
        if has_ga and row_a['gold'] != row_b['gold']:
            raise ValueError(
                f"{cohort_name} question {qid!r} gold answer mismatch: {row_a['gold']!r} vs {row_b['gold']!r}"
            )
    if (meta_a is None) != (meta_b is None):
        raise ValueError(f'{cohort_name} sealed eval config present on only one arm')
    if meta_a is None or meta_b is None:
        return
    cfg_a, cfg_b = meta_a.get('config') or {}, meta_b.get('config') or {}
    if cfg_a.get('step') != final_step or cfg_b.get('step') != final_step:
        raise ValueError(
            f"{cohort_name} eval config step mismatch with final step {final_step}: "
            f"{cfg_a.get('step')} vs {cfg_b.get('step')}"
        )
    qset = set(question_ids)
    if set(cfg_a.get('question_ids') or ()) != qset or set(cfg_b.get('question_ids') or ()) != qset:
        raise ValueError(f'{cohort_name} eval config question_ids do not match sealed responses')
    for key in _EVAL_CONFIG_KEYS:
        if (key in cfg_a or key in cfg_b) and cfg_a.get(key) != cfg_b.get(key):
            raise ValueError(
                f'{cohort_name} evaluation config mismatch on {key!r}: {cfg_a.get(key)!r} vs {cfg_b.get(key)!r}'
            )


def compare_loaded_arms(
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    *,
    refs_a: Mapping[str, Any] | None = None,
    null_draws: int = rrc.NULL_DRAWS,
    bootstrap_draws: int = rrc.BOOTSTRAP_DRAWS,
    seed: int = rrc.NULL_SEED,
    seeds_meta: Mapping[str, Any] | None = None,
    roots_meta: Mapping[str, str] | None = None,
    rec_a: Mapping[str, Any] | None = None,
    rec_b: Mapping[str, Any] | None = None,
    require_cohort150: bool | None = None,
    eval_meta_a: Mapping[str, Mapping[str, Any]] | None = None,
    eval_meta_b: Mapping[str, Mapping[str, Any]] | None = None,
    preflight_identities: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two loaded, hash-verified arms across seeds (survivors, null, paired accuracy, Rank-1 cosine, summary)."""
    shape_a, shape_b = tuple(arm_a['shape']), tuple(arm_b['shape'])
    if shape_a != shape_b:
        raise ValueError(f'arms differ in shape: {shape_a} vs {shape_b}')
    if int(arm_a['rank']) != int(arm_b['rank']):
        raise ValueError(f"seed comparison expects matching rank, got {arm_a['rank']} vs {arm_b['rank']}")
    final_a, final_b = int(arm_a['final']), int(arm_b['final'])
    if final_a != final_b:
        raise ValueError(f'arms differ in final step: {final_a} vs {final_b}')

    seeds_a, seeds_b, has_c150 = _validate_replication_parity(
        arm_a,
        arm_b,
        final_a=final_a,
        final_b=final_b,
        seeds_meta=seeds_meta,
        roots_meta=roots_meta,
        rec_a=rec_a,
        rec_b=rec_b,
        require_cohort150=require_cohort150,
    )
    if preflight_identities is not None:
        id_a = preflight_identities.get('seed_a')
        id_b = preflight_identities.get('seed_b')
        if (id_a is None) != (id_b is None):
            raise ValueError('sealed preflight identity present on only one root')
        if id_a is not None and id_b is not None:
            for key in _PREFLIGHT_INPUT_KEYS:
                if (key in id_a or key in id_b) and id_a.get(key) != id_b.get(key):
                    raise ValueError(f'seed_a and seed_b preflight identity differ on {key!r}')

    survivors = rrc.compare_survivors(
        arm_a['final_export'],
        arm_b['final_export'],
        shape=shape_a,
        draws=null_draws,
        seed=seed,
    )

    val_a, val_b = arm_a['val'][final_a], arm_b['val'][final_b]
    val_ids = sorted(val_a)
    if sorted(val_b) != val_ids:
        raise ValueError('seed_a and seed_b validation responses cover different question IDs')
    _validate_eval_parity(
        'val128_final',
        val_a,
        val_b,
        val_ids,
        final_step=final_a,
        meta_a=(eval_meta_a or {}).get('val128_final'),
        meta_b=(eval_meta_b or {}).get('val128_final'),
        require_gold=bool(eval_meta_a or eval_meta_b),
    )
    paired_evals: dict[str, dict[str, Any]] = {
        'val128_final': {
            'r1': val_a,
            'r0': val_b,
            'question_ids': val_ids,
            'references': {n: ref['val'] for n, ref in (refs_a or {}).items()},
        }
    }
    if has_c150:
        c_a = arm_a['cohort150'][final_a]
        c_b = arm_b['cohort150'][final_b]
        c_ids = sorted(c_a)
        if sorted(c_b) != c_ids:
            raise ValueError('seed_a and seed_b cohort150 responses cover different question IDs')
        _validate_eval_parity(
            'cohort150_final',
            c_a,
            c_b,
            c_ids,
            final_step=final_a,
            meta_a=(eval_meta_a or {}).get('cohort150_final'),
            meta_b=(eval_meta_b or {}).get('cohort150_final'),
            require_gold=bool(eval_meta_a or eval_meta_b),
        )
        paired_evals['cohort150_final'] = {'r1': c_a, 'r0': c_b, 'question_ids': c_ids}

    paired_accuracy = {
        name: rrc.compare_paired_accuracy(
            spec['r1'],
            spec['r0'],
            spec['question_ids'],
            references=spec.get('references'),
            bootstrap_draws=bootstrap_draws,
            seed=nm.derive_seed(seed, 'seed_paired', name),
        )
        for name, spec in sorted(paired_evals.items())
    }

    val_ce_and_hardening = rrc.compare_val_ce_and_hardening(
        arm_a['val_ce_rows'],
        arm_b['val_ce_rows'],
        r1_hardening=arm_a.get('hardening'),
        r0_hardening=arm_b.get('hardening'),
    )

    ce_a, ce_b = _extract_val_ce_map(arm_a), _extract_val_ce_map(arm_b)
    n_surv_a = len(arm_a['final_export']['survivors'])
    n_surv_b = len(arm_b['final_export']['survivors'])
    summary: dict[str, Any] = {
        'survivor_count': _summary_stats([n_surv_a, n_surv_b]),
        'final_val_ce': (
            _summary_stats([ce_a[final_a], ce_b[final_b]])
            if (final_a in ce_a and final_b in ce_b)
            else _summary_stats([])
        ),
        'val128_final_accuracy': _summary_stats([
            paired_accuracy['val128_final']['accuracy']['r1'],
            paired_accuracy['val128_final']['accuracy']['r0'],
        ]),
        'cohort150_final_accuracy': (
            _summary_stats([
                paired_accuracy['cohort150_final']['accuracy']['r1'],
                paired_accuracy['cohort150_final']['accuracy']['r0'],
            ])
            if 'cohort150_final' in paired_accuracy
            else _summary_stats([])
        ),
    }

    rank1_cos = _compare_rank1_directions(arm_a, arm_b)

    def _eval_prov(meta_map: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
        if not meta_map:
            return {}
        return {
            cname: {
                'config_sha256': m.get('config_sha256'),
                'responses_sha256': m.get('responses_sha256'),
                'scorer': (m.get('config') or {}).get('scorer'),
                'cap': (m.get('config') or {}).get('cap'),
                'eos_token_id': (m.get('config') or {}).get('eos_token_id'),
            }
            for cname, m in sorted(meta_map.items())
        }

    def _arm_meta(
        a: Mapping[str, Any],
        seed_info: Mapping[str, int],
        rec: Mapping[str, Any] | None,
        eval_meta: Mapping[str, Mapping[str, Any]] | None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            'arm': a['arm'],
            'rank': int(a['rank']),
            'run_id': a['run_id'],
            'plan_sha256': a['plan']['plan_sha256'],
            'final_step': int(a['final']),
            'seeds': dict(seed_info),
        }
        commit = (a.get('arm_seal') or {}).get('code_commit') or (rec or {}).get('code_commit')
        if commit:
            meta['code_commit'] = commit
        if 'export_path' in a and a['export_path'] is not None:
            meta['final_export_sha256'] = _sha(Path(a['export_path']))
        prov = _eval_prov(eval_meta)
        if prov:
            meta['eval_provenance'] = prov
        return meta

    out: dict[str, Any] = {
        'schema': SCHEMA,
        'labels': dict(LABELS),
        'alias_note': "In reused pair tables, 'r1' denotes seed_a and 'r0' denotes seed_b.",
        'inputs': {
            'seed_a': _arm_meta(arm_a, seeds_a, rec_a, eval_meta_a),
            'seed_b': _arm_meta(arm_b, seeds_b, rec_b, eval_meta_b),
        },
        'summary': summary,
        'survivors': survivors,
        'paired_accuracy': paired_accuracy,
        'val_ce_and_hardening': val_ce_and_hardening,
        'rank1_shared_direction': rank1_cos,
    }
    if roots_meta:
        out['roots'] = dict(roots_meta)
    return out


def compare_roots(
    root_a: str | Path,
    root_b: str | Path,
    *,
    arm_a: str = 'sparse-gold-sft-r1',
    arm_b: str = 'sparse-gold-sft-r1-s43',
    null_draws: int = rrc.NULL_DRAWS,
    bootstrap_draws: int = rrc.BOOTSTRAP_DRAWS,
    seed: int = rrc.NULL_SEED,
    require_cohort150: bool | None = None,
) -> dict[str, Any]:
    """Load and hash-verify both finished run roots, then compute the cross-seed comparison."""
    from pilot_eval import rewire_analysis as ran
    from pilot_eval import rewire_report as rr

    pa, pb = Path(root_a), Path(root_b)
    if pa.resolve() == pb.resolve() and arm_a == arm_b:
        raise ValueError(f'refusing self-comparison: root_a and root_b resolve to {pa.resolve()} with the same arm {arm_a!r}')
    rec_a, rec_b = rr.launch_record(pa), rr.launch_record(pb)
    loaded_a = ran.load_arm(pa, rec_a, arm_a)
    loaded_b = ran.load_arm(pb, rec_b, arm_b)
    refs_a = ran.load_references(pa)

    def _load_arm_eval_meta(root: Path, loaded: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        arm_dir = rr.paths(root)['runs'] / loaded['run_id']
        fstep = int(loaded['final'])
        meta: dict[str, dict[str, Any]] = {
            'val128_final': _load_verified_eval_meta(arm_dir / 'eval' / str(fstep) / 'greedy-val'),
        }
        c150_dir = arm_dir / 'eval' / str(fstep) / 'greedy-cohort150'
        if loaded.get('cohort150') and fstep in loaded['cohort150'] and c150_dir.is_dir():
            meta['cohort150_final'] = _load_verified_eval_meta(c150_dir)
        return meta

    return compare_loaded_arms(
        loaded_a,
        loaded_b,
        refs_a=refs_a,
        null_draws=null_draws,
        bootstrap_draws=bootstrap_draws,
        seed=seed,
        seeds_meta={'seed_a': rec_a['seeds'], 'seed_b': rec_b['seeds']},
        roots_meta={'seed_a': str(pa), 'seed_b': str(pb)},
        rec_a=rec_a,
        rec_b=rec_b,
        require_cohort150=require_cohort150,
        eval_meta_a=_load_arm_eval_meta(pa, loaded_a),
        eval_meta_b=_load_arm_eval_meta(pb, loaded_b),
        preflight_identities={
            'seed_a': _load_preflight_identity(pa),
            'seed_b': _load_preflight_identity(pb),
        },
    )


def _fmt(x: Any, d: int = 4) -> str:
    return '—' if x is None else f'{x:.{d}f}' if isinstance(x, float) else str(x)


def markdown(comp: Mapping[str, Any]) -> str:
    """Render a concise Markdown report directly from the sealed ``seed_comparison.json`` payload."""
    ia, ib = comp['inputs']['seed_a'], comp['inputs']['seed_b']
    surv = comp['survivors']
    null = surv['layer_matched_null']
    sum_b = comp['summary']
    lines = [
        f"# Cross-seed comparison: {ia['arm']} vs {ib['arm']} (rank {ia['rank']})",
        '',
        f"- **seed_a:** `{ia['arm']}` (`{ia['run_id']}`, plan `{ia['plan_sha256'][:12]}`)",
        f"- **seed_b:** `{ib['arm']}` (`{ib['run_id']}`, plan `{ib['plan_sha256'][:12]}`)",
        f"- **Note:** {(comp.get('labels') or {}).get('k2-lambda-caveat', LABELS['k2-lambda-caveat'])}",
        '',
        '## Two-seed summary (mean ± half-range)',
        '',
        '| Metric | seed_a | seed_b | Mean | Half-range (±) | Sample SD |',
        '|---|---|---|---|---|---|',
    ]
    for label, key, decimals in (
        ('Binary survivors', 'survivor_count', 1),
        ('Final validation CE', 'final_val_ce', 4),
        ('Validation greedy acc', 'val128_final_accuracy', 4),
        ('Cohort150 greedy acc (exploratory)', 'cohort150_final_accuracy', 4),
    ):
        st = sum_b[key]
        va, vb = (st['values'][0], st['values'][1]) if len(st['values']) == 2 else (None, None)
        lines.append(
            f"| {label} | {_fmt(va, decimals)} | {_fmt(vb, decimals)} | {_fmt(st['mean'], decimals)} | "
            f"{_fmt(st['half_range'], decimals)} | {_fmt(st['sd'], decimals)} |"
        )
    lines += [
        '',
        '## Survivor overlap',
        '',
        f"- Shared: **{surv['intersection_count']}**, Union: **{surv['union_count']}**, "
        f"Jaccard: **{_fmt(surv['jaccard'], 4)}**",
        f"- Layer-matched null: expected {_fmt(null['exact']['expected'], 2)}, "
        f"null median {_fmt(null['null']['median'], 1)} "
        f"(2.5–97.5%: [{_fmt(null['null']['p2_5'], 1)}, {_fmt(null['null']['p97_5'], 1)}]), "
        f"exact p_upper = `{null['exact']['p_upper']:.3e}`",
        '',
        '## Paired accuracy',
        '',
        '| Cohort | seed_a acc | seed_b acc | Δ (b − a, pp) | 95% CI (pp) | McNemar p |',
        '|---|---|---|---|---|---|',
    ]
    for name, p in sorted(comp['paired_accuracy'].items()):
        d = p['r0_vs_r1']['delta_pp_b_minus_a']
        lines.append(
            f"| {name} (n={p['questions']}) | {_fmt(p['accuracy']['r1'], 4)} | {_fmt(p['accuracy']['r0'], 4)} | "
            f"{_fmt(d['estimate'], 2)} | [{_fmt(d['p2.5'], 2)}, {_fmt(d['p97.5'], 2)}] | "
            f"{p['r0_vs_r1']['mcnemar_exact_p']:.4g} |"
        )
    cos = comp.get('rank1_shared_direction')
    if cos and cos.get('summary'):
        s = cos['summary']
        ref = cos.get('random_reference') or {}
        lines += [
            '',
            '## Rank-1 shared direction cosine `|cos(a_seedA, a_seedB)|`',
            '',
            f"- Overall mean: **{_fmt(s['mean_abs_cosine'], 4)}**, median: **{_fmt(s['median_abs_cosine'], 4)}** "
            f"(gate mean {_fmt(s['per_part_mean'].get('gate'), 4)}, "
            f"up mean {_fmt(s['per_part_mean'].get('up'), 4)}; "
            f"random baseline mean {_fmt(ref.get('mean'), 4)})",
        ]
    return '\n'.join(lines) + '\n'


def seal_comparison(comp: Mapping[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """Seal ``seed_comparison.json`` via ``attribution_units.seal_run`` and render ``seed_comparison.md``."""
    out = Path(out_dir)
    au.seal_run(out, {'seed_comparison.json': dict(comp)})
    au.verify_run(out)
    loaded = json.loads((out / 'seed_comparison.json').read_text(encoding='utf-8'))
    (out / 'seed_comparison.md').write_text(markdown(loaded), encoding='utf-8')
    return loaded


def compare_and_seal(
    root_a: str | Path,
    root_b: str | Path,
    out_dir: str | Path,
    *,
    arm_a: str = 'sparse-gold-sft-r1',
    arm_b: str = 'sparse-gold-sft-r1-s43',
    null_draws: int = rrc.NULL_DRAWS,
    bootstrap_draws: int = rrc.BOOTSTRAP_DRAWS,
    seed: int = rrc.NULL_SEED,
    require_cohort150: bool | None = None,
) -> dict[str, Any]:
    """Verify both runs, compute cross-seed comparison, seal JSON, and write Markdown summary."""
    comp = compare_roots(
        root_a,
        root_b,
        arm_a=arm_a,
        arm_b=arm_b,
        null_draws=null_draws,
        bootstrap_draws=bootstrap_draws,
        seed=seed,
        require_cohort150=require_cohort150,
    )
    return seal_comparison(comp, out_dir)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root-a', required=True, help='Seed-42 run directory (holds c-attribution/)')
    parser.add_argument('--root-b', required=True, help='Seed-43 run directory (holds c-attribution/)')
    parser.add_argument('--arm-a', default='sparse-gold-sft-r1')
    parser.add_argument('--arm-b', default='sparse-gold-sft-r1-s43')
    parser.add_argument('--out', required=True, help='Directory to seal seed_comparison.json and write seed_comparison.md')
    parser.add_argument('--null-draws', type=int, default=rrc.NULL_DRAWS)
    parser.add_argument('--bootstrap-draws', type=int, default=rrc.BOOTSTRAP_DRAWS)
    parser.add_argument('--seed', type=int, default=rrc.NULL_SEED)
    args = parser.parse_args(argv)
    loaded = compare_and_seal(
        args.root_a,
        args.root_b,
        args.out,
        arm_a=args.arm_a,
        arm_b=args.arm_b,
        null_draws=args.null_draws,
        bootstrap_draws=args.bootstrap_draws,
        seed=args.seed,
    )
    print(json.dumps({
        'out': str(args.out),
        'jaccard': loaded['survivors']['jaccard'],
        'intersection_count': loaded['survivors']['intersection_count'],
        'survivor_counts': loaded['summary']['survivor_count']['values'],
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
