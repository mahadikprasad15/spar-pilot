"""Tests for cross-seed comparison (``rewire_seed_comparison``) and single-arm Seed-43 reporting/analysis. CPU only."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from pilot_eval import attribution_units as au
from pilot_eval import c_attribution_chain as cc
from pilot_eval import c_attribution_generation as cg
from pilot_eval import hard_concrete as hc
from pilot_eval import rewire_analysis as ra_drv
from pilot_eval import rewire_chain as rc
from pilot_eval import rewire_checkpoint as rckpt
from pilot_eval import rewire_dynamics as rd
from pilot_eval import rewire_module as rm
from pilot_eval import rewire_rank_comparison as rrc
from pilot_eval import rewire_report as rr
from pilot_eval import rewire_seed_comparison as rsc
from pilot_eval import sparse_rewiring_plan as sp
from pilot_eval.workflow import _hash

FIXTURE_CONFIG = Path(__file__).resolve().parent / 'fixtures' / 'rewire' / 'config.json'


def _export(pairs: list[tuple[int, int]], *, frozen: bool = True) -> dict:
    return {
        'schema': rrc.SURVIVOR_EXPORT_SCHEMA,
        'step': 1024,
        'frozen': frozen,
        'survivors_omitted': False,
        'counts': {
            'total': {
                'expected_active': float(len(pairs)),
                'nonzero_z_det': len(pairs),
                'binary_survivors': len(pairs) if frozen else None,
            }
        },
        'survivors': [{'layer': l, 'neuron': n, 'log_alpha': 20.0, 'norm_gate': 1.0, 'norm_up': 0.5} for l, n in pairs],
    }


def _responses(correct_indices: set[int], n: int = 8, prefix: str = 'q') -> dict[str, dict]:
    return {
        f'{prefix}{i}': {'question_id': f'{prefix}{i}', 'gold': f'ans-{prefix}-{i}',
                          'reward': 1 if i in correct_indices else 0,
                          'invalid': False, 'capped': False, 'n_tokens': 50}
        for i in range(n)
    }


def _loaded_arm_fixture(
    *,
    arm: str,
    rank: int,
    run_id: str,
    read_seed: int,
    survivors: list[tuple[int, int]],
    a_gate: np.ndarray,
    a_up: np.ndarray,
    val_correct: set[int],
    c150_correct: set[int],
    val_ce: float,
    shape: tuple[int, int] = (2, 32),
    final_step: int = 3,
) -> dict:
    return {
        'arm': arm,
        'rank': rank,
        'run_id': run_id,
        'shape': shape,
        'final': final_step,
        'plan': {
            'plan_sha256': f'plan-{arm}-s{read_seed}',
            'checkpoints': [0, 2, final_step],
            'cohort150_steps': [final_step],
            'optimizer': {'reads': {'lr': 3e-3}},
            'inputs': {'training_items_sha256': 'items-sha', 'gold_order_sha256': 'order-sha'},
            'settings': {
                'model': {'layers': shape[0], 'hidden': 16, 'intermediate': shape[1]},
                'data': {'training_examples': 512, 'examples_per_step': 8},
                'training': {'steps': final_step, 'freeze_after_step': 2},
                'objective': {'l0_lambda': 6e-4},
                'hard_concrete': {'beta': 2.0 / 3.0, 'gamma': -0.1, 'zeta': 1.1, 'log_alpha_init': 1.0},
                'runtime': {'dtype': 'float32', 'precision': 'ieee'},
                'evaluation': {'cap': 1024, 'eos_token_id': 2, 'cohort150': {'steps': [final_step], 'role': 'evaluation-only'}},
                'seeds': {'data_order_base': 42, 'read_init_base': read_seed, 'mask_noise': 1000 + read_seed},
            },
        },
        'final_export': _export(survivors),
        'val': {final_step: _responses(val_correct, n=10, prefix='v')},
        'cohort150': {final_step: _responses(c150_correct, n=10, prefix='c')},
        'val_ce_rows': [{'step': 0, 'val_ce': 0.57}, {'step': final_step, 'val_ce': val_ce}],
        'hardening': {'freeze_step': 2, 'val_ce_before': val_ce + 0.01, 'val_ce_after': val_ce,
                      'pre_nonzero': len(survivors), 'post_binary': len(survivors)},
        'learned': {'a': {'gate': {0: a_gate, 1: a_gate}, 'up': {0: a_up, 1: a_up}}},
    }


def _tiny_model(seed: int) -> Qwen2ForCausalLM:
    cfg = json.loads(FIXTURE_CONFIG.read_text(encoding='utf-8'))
    cfg.update(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
               bos_token_id=1, eos_token_id=2, torch_dtype='float32')
    torch.manual_seed(seed)
    m = Qwen2ForCausalLM(Qwen2Config(**cfg)).to(dtype=torch.float32)
    m.config._attn_implementation = 'eager'
    return m


def _eval_unit_files(
    qids: list[str],
    correct: set[int],
    *,
    cohort: str,
    step: int,
    scorer: str = 'gsm8k_flexible_v3',
    gold_override: dict[str, str] | None = None,
) -> dict[str, object]:
    golds = gold_override or {}
    rows = [json.dumps({'question_id': qid, 'gold': golds.get(qid, f'ans-{qid}'),
                        'reward': 1 if idx in correct else 0,
                        'invalid': False, 'capped': False, 'n_tokens': 40})
            for idx, qid in enumerate(qids)]
    n = len(qids)
    c = sum(1 for idx in range(n) if idx in correct)
    scores = {
        'cohort': cohort, 'step': step, 'questions': n, 'correct': c,
        'accuracy': c / n, 'invalid': 0, 'capped': 0, 'tokens_mean': 40.0, 'tokens_median': 40.0,
        'exploratory': cohort == rr.TEST_COHORT,
    }
    return {
        'responses.jsonl': '\n'.join(rows) + '\n',
        'scores.json': scores,
        'config.json': {
            'schema': 'sparse-rewiring/eval-config-v1',
            'cohort': cohort,
            'step': step,
            'exploratory': cohort == rr.TEST_COHORT,
            'question_ids': list(qids),
            'pad_token_id': 0,
            'eos_token_id': 2,
            'cap': 4,
            'batch_size': 2,
            'greedy_args': {'do_sample': False, 'repetition_penalty': 1.0},
            'scorer': scorer,
        },
    }


def _build_verified_root(
    root: Path,
    *,
    label: str,
    arm: str,
    run_id: str,
    read_seed: int,
    survivors: list[tuple[int, int]],
    a_vec: np.ndarray,
    val_correct: set[int],
    c150_correct: set[int],
    val_ce: float,
    code_commit: str = 'deadbeef',
    l0_lambda: float = 6e-4,
    read_lr: float = 3e-3,
    include_cohort150: bool = True,
    scorer: str = 'gsm8k_flexible_v3',
    c150_gold_override: dict[str, str] | None = None,
    preflight_val_q_sha: str | None = 'val-questions-sha',
) -> Path:
    """Create a minimal, hash-verified run root compatible with rewire_report, rewire_analysis, & seed comparison."""
    record = {
        'schema': sp.LAUNCH_SCHEMA,
        'mode': 'production',
        'label': label,
        'code_commit': code_commit,
        'pod_id': 'pod-cpu-1',
        'volume_identity': 'vol-01',
        'hardware': {'gpu': 'A100-80GB', 'count': 1},
        'arms': {arm: {'run_id': run_id, 'rank': 1, 'read_lr': read_lr}},
        'model': {'layers': 2, 'hidden': 16, 'intermediate': 32, 'parts': ['gate', 'up'], 'positions': 'all-unpadded'},
        'data': {'training_examples': 512, 'examples_per_step': 8},
        'training': {'steps': 3, 'warmup_steps': 1, 'freeze_after_step': 2},
        'objective': {'l0_lambda': l0_lambda, 'l0_term': 'once-per-step-expected-active'},
        'optimizer': {'reads': {'betas': [0.9, 0.99], 'eps': 1e-8, 'weight_decay': 0.0, 'clip_norm': 1.0},
                      'masks': {'lr': 0.1, 'betas': [0.9, 0.99], 'eps': 1e-8, 'weight_decay': 0.0, 'clip': 'none'}},
        'hard_concrete': {'beta': 2.0 / 3.0, 'gamma': -0.1, 'zeta': 1.1, 'log_alpha_init': 1.0},
        'runtime': {'dtype': 'float32', 'precision': 'ieee'},
        'seeds': {'data_order_base': 42, 'read_init_base': read_seed, 'mask_noise': 1000 + read_seed},
        'checkpoints': [0, 2, 3],
        'cadences': {'step_metrics_every': 1, 'validation_ce_every': 2, 'gate_snapshot_every': 2},
        'evaluation': {'cap': 4, 'eos_token_id': 2, 'cohort150': {'steps': [3], 'role': 'evaluation-only'}},
        'inputs': {'gold_plan': 'gold/sft.config.json', 'gold_order': 'gold/order.json',
                   'sources': {'gold-sft': {'adapter_role': 'adapter:gold-sft:64'}}},
    }
    au.seal_run(root / cc.LAUNCH_DIR / 'attempt-001', {'launch_record.json': record})
    au.seal_run(root / cc.SIGNOFF_DIR, {'signoff.json': {'decision': 'accept', 'by': 'auto'}})
    au.seal_run(root / rc.QUALIFICATION_DIR / 'summary',
                {'qualification.json': {'checks': {f'{arm}:zero_update': True}, 'details': {arm: {'estimates': {}}}}})

    val_qids = [f'val:{i}' for i in range(6)]
    c150_qids = [f'c150:{i}' for i in range(6)]
    au.seal_run(root / rc.REFERENCES_DIR / 'summary',
                {'references.json': {'untuned': {'step': 0, 'val_ce': 0.58},
                                     'gold-sft': {'step': 64, 'val_ce': 0.40}}})
    au.seal_run(root / rc.REFERENCES_DIR / 'untuned-step-0' / 'greedy-val',
                _eval_unit_files(val_qids, {0, 1, 2, 3, 4}, cohort=rr.VAL_COHORT, step=0))
    au.seal_run(root / rc.REFERENCES_DIR / 'gold-sft-step-64' / 'greedy-val',
                _eval_unit_files(val_qids, {0, 1, 2, 3}, cohort=rr.VAL_COHORT, step=64))

    plan = {
        'schema': sp.PLAN_SCHEMA,
        'arm': arm,
        'run_id': run_id,
        'rank': 1,
        'checkpoints': [0, 2, 3],
        'validation_steps': [0, 2, 3],
        'gate_snapshot_steps': [0, 2],
        'settle_steps': [2],
        'cohort150_steps': [3],
        'optimizer': {'reads': dict(record['optimizer']['reads'], lr=read_lr),
                      'masks': dict(record['optimizer']['masks'])},
        'inputs': {'training_items_sha256': 'gold-items-sha', 'gold_order_sha256': 'gold-order-sha'},
        'settings': {
            'model': {'layers': 2, 'hidden': 16, 'intermediate': 32},
            'data': dict(record['data']),
            'training': {'steps': 3, 'freeze_after_step': 2},
            'objective': dict(record['objective']),
            'hard_concrete': dict(record['hard_concrete']),
            'runtime': dict(record['runtime']),
            'evaluation': dict(record['evaluation']),
            'seeds': dict(record['seeds']),
            'storage': {
                'checkpoint_contents': ['read_factors', 'log_alpha', 'seal'],
                'optimizer_state': 'none',
                'interruption': 'restart-from-step-0',
            },
        },
    }
    plan['checkpoint_bytes'] = rckpt.payload_bytes(plan)
    plan['plan_sha256'] = sp.plan_sha256(plan)

    arm_dir = rr.paths(root)['runs'] / run_id
    model = _tiny_model(read_seed)
    rm.install(model, rank=1, seed=read_seed)
    with torch.no_grad():
        for m in rm.modules(model):
            m.rewire_A_gate.copy_(torch.tensor(a_vec, dtype=torch.float32))
            m.rewire_A_up.copy_(torch.tensor(a_vec, dtype=torch.float32))
            m.rewire_log_alpha.fill_(-20.0)
        for l, n in survivors:
            rm.modules(model)[l].rewire_log_alpha[n] = 20.0

    rt_sha = _hash({'device': 'cpu'})
    sink = rckpt.CheckpointSink(arm_dir, plan, runtime_sha256=rt_sha, code_commit=code_commit)
    for step in range(4):
        sink(step, model)

    surv_export = _export(survivors)
    hc.seal_survivor_export(arm_dir / 'masks' / 'step-3', surv_export, filename='3.json')

    la_map = {m.layer: m.rewire_log_alpha for m in rm.modules(model)}
    rd.save_log_alpha_snapshot(arm_dir / 'masks' / 'trace' / '0.npz', la_map, step=0)
    rd.save_log_alpha_snapshot(arm_dir / 'masks' / 'trace' / '2.npz', la_map, step=2)

    for step in range(4):
        row = rd.step_dynamics_row(
            step=step,
            log_alpha_by_layer=la_map,
            norms_gate_by_layer={l: torch.zeros(32) for l in (0, 1)},
            norms_up_by_layer={l: torch.zeros(32) for l in (0, 1)},
            ce_loss=0.5 - 0.03 * step,
            frozen=(step >= 2),
        )
        rd.append_jsonl(arm_dir / 'logs' / 'steps.jsonl', row, strict_monotonic_step=True)
    for step, ce in ((0, 0.58), (2, val_ce + 0.02), (3, val_ce)):
        rd.append_jsonl(arm_dir / 'logs' / 'validation.jsonl', {'step': step, 'val_ce': ce}, strict_monotonic_step=True)
    rd.append_jsonl(arm_dir / 'logs' / 'settle.jsonl',
                    {'step': 2, 'jaccard': 0.99, 'expected_active_rel_change': 0.01},
                    strict_monotonic_step=True)
    (arm_dir / 'hardening.json').write_text(json.dumps({
        'freeze_step': 2, 'pre_nonzero': len(survivors), 'post_binary': len(survivors),
        'val_ce_before': val_ce + 0.02, 'val_ce_after': val_ce,
    }))
    rckpt.seal_arm(arm_dir, plan, runtime_sha256=rt_sha, code_commit=code_commit, files=['logs/steps.jsonl'])
    rc.seal_arm_evidence(arm_dir, plan)

    for ckpt in (0, 2, 3):
        c_set = val_correct if ckpt == 3 else {0, 1, 2}
        au.seal_run(
            arm_dir / 'eval' / str(ckpt) / 'greedy-val',
            _eval_unit_files(val_qids, c_set, cohort=rr.VAL_COHORT, step=ckpt, scorer=scorer),
        )
    if include_cohort150:
        au.seal_run(
            arm_dir / 'eval' / '3' / 'greedy-cohort150',
            _eval_unit_files(
                c150_qids,
                c150_correct,
                cohort=rr.TEST_COHORT,
                step=3,
                scorer=scorer,
                gold_override=c150_gold_override,
            ),
        )
    if preflight_val_q_sha is not None:
        au.seal_run(
            root / rc.PREFLIGHT_DIR / 'attempt-001',
            {
                'preflight.json': {
                    'ok': True,
                    'identity': {
                        'model_files': [{'path': 'model.safetensors', 'sha256': 'model-sha'}],
                        'rows_sha256': 'rows-sha',
                        'val_items_sha256': 'val-items-sha',
                        'val_questions_sha256': preflight_val_q_sha,
                        'cohort150_sha256': 'cohort150-sha',
                        'plans_sha256': f'plans-{read_seed}-sha',
                        'runtime_sha256': rt_sha,
                        'code_commit': code_commit,
                    },
                }
            },
        )
    return root


class TestSeedComparison(unittest.TestCase):
    def test_compare_loaded_arms_math_overlap_cosine_and_error_bars(self) -> None:
        a_s42 = np.zeros(16, dtype=np.float64)
        a_s42[0] = 1.0
        a_up42 = np.array([1.0, 1.0] + [0.0] * 14, dtype=np.float64)
        a_s43 = -a_s42  # sign-flipped same direction -> |cos| = 1.0
        a_up43 = np.array([1.0, 0.0] + [0.0] * 14, dtype=np.float64)  # 45 deg -> |cos| = 1/sqrt(2)

        arm42 = _loaded_arm_fixture(
            arm='sparse-gold-sft-r1', rank=1, run_id='sparse-gold-sft-r1-1', read_seed=42,
            survivors=[(0, 1), (0, 2), (0, 3), (1, 5)],
            a_gate=a_s42, a_up=a_up42,
            val_correct={0, 1, 2, 3, 4, 5}, c150_correct={0, 1, 2, 3, 4},
            val_ce=0.40,
        )
        arm43 = _loaded_arm_fixture(
            arm='sparse-gold-sft-r1-s43', rank=1, run_id='sparse-gold-sft-r1-s43', read_seed=43,
            survivors=[(0, 1), (0, 2), (1, 5), (1, 6), (1, 7), (1, 8)],
            a_gate=a_s43, a_up=a_up43,
            val_correct={0, 1, 2, 3, 6, 7, 8, 9}, c150_correct={0, 1, 2, 3, 5, 6},
            val_ce=0.42,
        )

        comp = rsc.compare_loaded_arms(arm42, arm43, null_draws=200, bootstrap_draws=200)
        self.assertEqual(comp['schema'], rsc.SCHEMA)
        # Survivors: 4 vs 6; shared = 3 ((0,1),(0,2),(1,5)); union = 7 -> Jaccard = 3/7
        self.assertEqual(comp['survivors']['intersection_count'], 3)
        self.assertEqual(comp['survivors']['union_count'], 7)
        self.assertAlmostEqual(comp['survivors']['jaccard'], 3.0 / 7.0, places=10)
        # 2-seed summary error bars: counts 4 & 6 -> mean 5.0, half_range 1.0, sd sqrt(2)
        sc = comp['summary']['survivor_count']
        self.assertAlmostEqual(sc['mean'], 5.0)
        self.assertAlmostEqual(sc['half_range'], 1.0)
        self.assertAlmostEqual(sc['sd'], math.sqrt(2.0), places=10)
        # Val CE: 0.40 & 0.42 -> mean 0.41, half_range 0.01
        self.assertAlmostEqual(comp['summary']['final_val_ce']['mean'], 0.41, places=10)
        self.assertAlmostEqual(comp['summary']['final_val_ce']['half_range'], 0.01, places=10)
        # Paired accuracy: val128 both=4, r1_only(s42)=2, r0_only(s43)=4
        vp = comp['paired_accuracy']['val128_final']['r0_vs_r1']
        self.assertAlmostEqual(vp['mcnemar_exact_p'], cg.mcnemar_exact(4, 2), places=10)
        # Rank-1 shared direction cosine: gate=1.0, up=1/sqrt(2)
        cos = comp['rank1_shared_direction']
        self.assertAlmostEqual(cos['summary']['per_part_mean']['gate'], 1.0, places=10)
        self.assertAlmostEqual(cos['summary']['per_part_mean']['up'], 1.0 / math.sqrt(2.0), places=10)

        # Rank mismatch refused
        bad = dict(arm43, rank=0)
        with self.assertRaises(ValueError):
            rsc.compare_loaded_arms(arm42, bad, null_draws=10, bootstrap_draws=10)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'seed-cmp'
            loaded = rsc.seal_comparison(comp, out)
            self.assertEqual(au.verify_run(out), {'seed_comparison.json'})
            md = (out / 'seed_comparison.md').read_text(encoding='utf-8')
            self.assertIn('sparse-gold-sft-r1-s43', md)
            self.assertEqual(loaded['survivors']['intersection_count'], 3)

    def test_end_to_end_single_arm_seed43_report_analysis_and_cli_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rng = np.random.default_rng(7)
            a_vec = rng.normal(size=16)
            root42 = _build_verified_root(
                base / 'sparse-rewiring-production',
                label='production',
                arm='sparse-gold-sft-r1',
                run_id='sparse-gold-sft-r1-1',
                read_seed=42,
                survivors=[(0, 1), (0, 3), (1, 4)],
                a_vec=a_vec,
                val_correct={0, 1, 2, 3},
                c150_correct={0, 1, 2, 3, 4},
                val_ce=0.41,
            )
            # Different code commits are explicitly permitted across seed 42 vs seed 43
            root43 = _build_verified_root(
                base / 'sparse-rewiring-production-r1-seed43',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3), (1, 7)],
                a_vec=-2.5 * a_vec,
                val_correct={0, 1, 2, 4},
                c150_correct={0, 1, 2, 3, 5},
                val_ce=0.43,
                code_commit='168d5aa0',
            )

            # Single-arm seed-43 run works cleanly through rewire_analysis & rewire_report
            done43 = ra_drv.run(root43)
            self.assertIn('standalone:sparse-gold-sft-r1-s43', done43)
            self.assertIn('skipped', done43['rank-comparison'])
            report43 = rr.build(root43)
            self.assertEqual(list(report43['arms']), ['sparse-gold-sft-r1-s43'])
            self.assertEqual(report43['arms']['sparse-gold-sft-r1-s43']['survivors']['count'], 3)

            # Cross-seed CLI compares & seals verified seed42 vs seed43 outputs
            out_dir = base / 'seed-comparison'
            code = rsc.main([
                '--root-a', str(root42),
                '--root-b', str(root43),
                '--out', str(out_dir),
                '--null-draws', '100',
                '--bootstrap-draws', '100',
            ])
            self.assertEqual(code, 0)
            au.verify_run(out_dir)
            saved = json.loads((out_dir / 'seed_comparison.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['inputs']['seed_a']['seeds'], {'data_order_base': 42, 'read_init_base': 42, 'mask_noise': 1042})
            self.assertEqual(saved['inputs']['seed_b']['seeds'], {'data_order_base': 42, 'read_init_base': 43, 'mask_noise': 1043})
            self.assertEqual(saved['inputs']['seed_a']['code_commit'], 'deadbeef')
            self.assertEqual(saved['inputs']['seed_b']['code_commit'], '168d5aa0')
            self.assertEqual(saved['inputs']['seed_a']['eval_provenance']['val128_final']['scorer'], 'gsm8k_flexible_v3')
            self.assertEqual(saved['inputs']['seed_b']['eval_provenance']['cohort150_final']['scorer'], 'gsm8k_flexible_v3')
            self.assertEqual(saved['survivors']['intersection_count'], 2)
            self.assertAlmostEqual(saved['survivors']['jaccard'], 0.5, places=10)
            self.assertAlmostEqual(saved['rank1_shared_direction']['summary']['mean_abs_cosine'], 1.0, places=6)
            self.assertTrue((out_dir / 'seed_comparison.md').is_file())

    def test_refuses_self_comparison_identical_seeds_protocol_mismatch_and_missing_cohort150(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            a_vec = np.random.default_rng(11).normal(size=16)
            root42 = _build_verified_root(
                base / 'r42',
                label='production',
                arm='sparse-gold-sft-r1',
                run_id='sparse-gold-sft-r1-1',
                read_seed=42,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
            )

            # 1. Self-comparison (same root & arm on both sides) must raise ValueError and never seal
            with self.assertRaises(ValueError) as ctx:
                rsc.compare_and_seal(
                    root42, root42, base / 'bad-self',
                    arm_a='sparse-gold-sft-r1', arm_b='sparse-gold-sft-r1',
                    null_draws=20, bootstrap_draws=20,
                )
            self.assertIn('self-comparison', str(ctx.exception))
            self.assertFalse((base / 'bad-self').exists())

            # 2. Distinct root directories with identical seed (42 vs 42) must be refused
            root42_copy = _build_verified_root(
                base / 'r42-dup',
                label='production-copy',
                arm='sparse-gold-sft-r1-copy',
                run_id='sparse-gold-sft-r1-copy',
                read_seed=42,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
            )
            with self.assertRaises(ValueError) as ctx_dup:
                rsc.compare_roots(
                    root42, root42_copy,
                    arm_a='sparse-gold-sft-r1', arm_b='sparse-gold-sft-r1-copy',
                    null_draws=20, bootstrap_draws=20,
                )
            self.assertIn('identical seeds', str(ctx_dup.exception))

            # 3. Protocol mismatch (e.g. different l0_lambda or read_lr) must be refused
            root43_bad_lam = _build_verified_root(
                base / 'r43-lam',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
                l0_lambda=1.5e-4,
            )
            with self.assertRaises(ValueError) as ctx_lam:
                rsc.compare_roots(root42, root43_bad_lam, null_draws=20, bootstrap_draws=20)
            self.assertIn('objective', str(ctx_lam.exception))

            root43_bad_lr = _build_verified_root(
                base / 'r43-lr',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
                read_lr=1e-3,
            )
            with self.assertRaises(ValueError) as ctx_lr:
                rsc.compare_roots(root42, root43_bad_lr, null_draws=20, bootstrap_draws=20)
            self.assertIn('read_lr', str(ctx_lr.exception))

            # 4. Missing final cohort150 unit must raise ValueError (never write cohort150 n=0)
            root43_no_c150 = _build_verified_root(
                base / 'r43-noc150',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
                include_cohort150=False,
            )
            with self.assertRaises(ValueError) as ctx_c150:
                rsc.compare_and_seal(root42, root43_no_c150, base / 'bad-c150', null_draws=20, bootstrap_draws=20)
            self.assertIn('cohort150', str(ctx_c150.exception))
            self.assertFalse((base / 'bad-c150').exists())

            # 5. Mismatched sealed eval scorer (with identical question_ids) must fail without sealing
            root43_bad_scorer = _build_verified_root(
                base / 'r43-scorer',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
                scorer='alt_scorer_v99',
            )
            with self.assertRaises(ValueError) as ctx_scorer:
                rsc.compare_and_seal(root42, root43_bad_scorer, base / 'bad-scorer', null_draws=20, bootstrap_draws=20)
            self.assertIn('scorer', str(ctx_scorer.exception))
            self.assertFalse((base / 'bad-scorer').exists())

            # 6. Mismatched gold answer in sealed cohort150 responses (with identical question_ids) must fail
            root43_bad_gold = _build_verified_root(
                base / 'r43-gold',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
                c150_gold_override={'c150:0': '999999'},
            )
            with self.assertRaises(ValueError) as ctx_gold:
                rsc.compare_and_seal(root42, root43_bad_gold, base / 'bad-gold', null_draws=20, bootstrap_draws=20)
            self.assertIn('gold answer mismatch', str(ctx_gold.exception))
            self.assertFalse((base / 'bad-gold').exists())

            # 7. Mismatched preflight input fingerprint must fail
            root43_bad_pre = _build_verified_root(
                base / 'r43-pre',
                label='production-r1-seed43',
                arm='sparse-gold-sft-r1-s43',
                run_id='sparse-gold-sft-r1-s43',
                read_seed=43,
                survivors=[(0, 1), (0, 3)],
                a_vec=a_vec,
                val_correct={0, 1, 2},
                c150_correct={0, 1, 2, 3},
                val_ce=0.41,
                preflight_val_q_sha='different-val-questions-sha',
            )
            with self.assertRaises(ValueError) as ctx_pre:
                rsc.compare_roots(root42, root43_bad_pre, null_draws=20, bootstrap_draws=20)
            self.assertIn('preflight identity', str(ctx_pre.exception))

    def test_pod_runbook_installs_matplotlib_pins_seed43_and_notes_k2_lambda(self) -> None:
        runbook = (
            Path(__file__).resolve().parents[1] / '.scratch' / 'sparse-rewiring-gsm8k' / 'pod-runbook.md'
        ).read_text(encoding='utf-8')
        self.assertIn('matplotlib', runbook)
        self.assertIn('sparse-rewiring/gold-r1-seed43', runbook)
        self.assertIn('1.543e-4', runbook)
        sec12 = runbook.split('## 12. Rank-1 Seed-43 replication', 1)[1]
        idx_export = sec12.index('export REPO=/root/spar-pilot')
        idx_clone = sec12.index('git clone --branch sparse-rewiring/gold-r1-seed43')
        idx_checkout = sec12.index('git -C $REPO checkout')
        idx_pip = sec12.index('matplotlib')
        idx_seal = sec12.index('pilot_eval.rewire_launch seal')
        self.assertLess(idx_export, idx_clone)
        self.assertLess(idx_clone, idx_checkout)
        self.assertLess(idx_checkout, idx_pip)
        self.assertLess(idx_pip, idx_seal)


if __name__ == '__main__':
    unittest.main()
