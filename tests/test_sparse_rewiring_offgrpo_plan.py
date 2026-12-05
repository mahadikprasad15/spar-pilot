"""CPU unit tests for Offline GRPO sparse-rewiring plan, schema, pool loading, and two-sided gate routing."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import rewire_checkpoint as rckpt
from pilot_eval import sparse_rewiring_k2_plan as k2p
from pilot_eval import sparse_rewiring_offgrpo_plan as ogp
from pilot_eval import sparse_rewiring_plan as sp
from pilot_eval.attribution_chain import LaunchRefused
from pilot_eval.training import file_hash
from pilot_eval.workflow import _hash

OFFGRPO_DRAFT = REPO / '.scratch/sparse-rewiring-offline-grpo/launch-record-offgrpo-scaled-draft.yaml'
OFFGRPO_REHEARSAL = REPO / '.scratch/sparse-rewiring-offline-grpo/launch-record-offgrpo-rehearsal-draft.yaml'
K2_DRAFT = REPO / '.scratch/sparse-rewiring-sampling-k2/launch-record-k2-matched-draft.yaml'
GOLD_DRAFT = REPO / '.scratch/sparse-rewiring-gsm8k/launch-record-draft.yaml'

FILL = {
    'inputs.artifact_root': '/w/inputs',
    'inputs.bundle': '/w/b.json',
    'inputs.model_dir': '/w/model',
    'inputs.work_dir': '/w',
    'inputs.val128_grpo_pool': '/w/val128_grpo_pool.json',
    'routing.headroom_summary': '/w/references/summary',
    'objective.l0_lambda': 1.5e-4,
}


def _signed_offgrpo(draft_path: Path = OFFGRPO_DRAFT, **overrides) -> dict:
    rec = yaml.safe_load(draft_path.read_text(encoding='utf-8'))
    for dotted, val in overrides.items():
        cur = rec
        keys = dotted.split('.')
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = val
    return rec


def _make_synthetic_pool(pool_dir: Path, *, num_windows: int = 64, prompts_per_window: int = 8) -> Path:
    pool_dir.mkdir(parents=True, exist_ok=True)
    windows = []
    q_idx = 0
    for w_idx in range(num_windows):
        win = []
        for p_idx in range(prompts_per_window):
            qid = f'gsm8k:train:{q_idx:04d}'
            q_idx += 1
            prompt_ids = [10, 11, 12 + (p_idx % 5)]
            draws = []
            for d_idx in range(8):
                tok_len = 3 + ((w_idx + p_idx + d_idx) % 4)
                comp_ids = [20 + d_idx + k for k in range(tok_len - 1)] + [151645]
                # Mixed rewards on even windows, all-wrong on every 5th window
                reward = 0 if (w_idx % 5 == 0) else (1 if d_idx < 3 else 0)
                draws.append({
                    'group_id': qid,
                    'draw_index': d_idx,
                    'draw_id': f'{qid}:draw:{d_idx}',
                    'generated_token_ids': comp_ids,
                    'completion_mask': [1] * len(comp_ids),
                    'reward_v3': reward,
                    'capped': False,
                    'stop_reason': 'eos',
                    'origin': 'test-pool',
                    'seed': d_idx,
                })
            win.append({
                'id': qid,
                'prompt': f'Question {qid}',
                'gold': '42',
                'input_ids': prompt_ids,
                'draws': draws,
            })
        windows.append(win)
    w_path = pool_dir / 'windows.json'
    w_path.write_text(json.dumps(windows), encoding='utf-8')
    handoff = {
        'protocol': 'offline-grpo-pool-handoff-v1',
        'plan_sha256': 'a' * 64,
        'windows_sha256': file_hash(w_path),
    }
    (pool_dir / 'handoff.json').write_text(json.dumps(handoff), encoding='utf-8')
    return pool_dir


class TestSparseRewiringOffGRPOPlan(unittest.TestCase):
    def test_existing_gold_and_k2_drafts_untouched(self) -> None:
        self.assertEqual(sp.draft_problems(GOLD_DRAFT), [])
        self.assertEqual(k2p.draft_problems(K2_DRAFT), [])

    def test_offgrpo_drafts_valid_and_refuse_unsigned_proposed(self) -> None:
        self.assertEqual(ogp.draft_problems(OFFGRPO_DRAFT), [])
        self.assertEqual(ogp.draft_problems(OFFGRPO_REHEARSAL), [])
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            unsigned = yaml.safe_load(OFFGRPO_DRAFT.read_text(encoding='utf-8'))
            unsigned['decisions']['OG-D5'] = '[proposed] unsigned LR'
            upath = td_p / 'unsigned.yaml'
            upath.write_text(yaml.safe_dump(unsigned, sort_keys=False), encoding='utf-8')
            probs = ogp.draft_problems(upath)
            self.assertEqual([p.split(' ')[0] for p in probs], ['decisions.OG-D5'])
            with self.assertRaises(LaunchRefused):
                ogp.finalize_draft(upath, td_p / 'r.json', code_commit='abc123', pod_id='pod1', fill=FILL)

    def test_seal_rejects_rank0_wrong_lr_string_float_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            draft = td_p / 'signed.yaml'
            draft.write_text(yaml.safe_dump(_signed_offgrpo(), sort_keys=False), encoding='utf-8')
            out = ogp.finalize_draft(draft, td_p / 'launch.json', code_commit='abc123', pod_id='pod1', fill=FILL)
            rec = ogp.load_launch_record(out, code_commit='abc123')
            self.assertEqual(rec['objective']['l0_lambda'], 1.5e-4)
            self.assertEqual(rec['executable_sha256'], k2p.executable_code_sha256())

            # Tampered JSON refused
            tampered = json.loads(out.read_text(encoding='utf-8'))
            tampered['objective']['l0_lambda'] = 6.0e-4
            out.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(LaunchRefused):
                ogp.load_launch_record(out, code_commit='abc123')

            # Wrong executable_sha256 refused
            draft2 = td_p / 'signed2.yaml'
            draft2.write_text(yaml.safe_dump(_signed_offgrpo(), sort_keys=False), encoding='utf-8')
            out2 = ogp.finalize_draft(draft2, td_p / 'launch2.json', code_commit='abc123', pod_id='pod1', fill=FILL)
            with self.assertRaises(LaunchRefused):
                ogp.load_launch_record(out2, code_commit='abc123', executable_sha256='0' * 64)

            # Rank 0 refused
            r0_draft = td_p / 'r0.yaml'
            r0 = _signed_offgrpo()
            r0['arms']['sparse-offgrpo-r1-scaled-s42']['rank'] = 0
            r0_draft.write_text(yaml.safe_dump(r0, sort_keys=False), encoding='utf-8')
            with self.assertRaises(LaunchRefused):
                ogp.finalize_draft(r0_draft, td_p / 'r0.json', code_commit='abc123', pod_id='pod1', fill=FILL)

            # Non-1.5e-3 production read_lr refused
            bad_lr = td_p / 'bad_lr.yaml'
            b = _signed_offgrpo()
            b['arms']['sparse-offgrpo-r1-scaled-s42']['read_lr'] = 3.0e-3
            bad_lr.write_text(yaml.safe_dump(b, sort_keys=False), encoding='utf-8')
            with self.assertRaises(LaunchRefused):
                ogp.finalize_draft(bad_lr, td_p / 'bad_lr.json', code_commit='abc123', pod_id='pod1', fill=FILL)

            # Stringified scientific notation float refused
            str_draft = td_p / 'str_float.yaml'
            str_draft.write_text(
                yaml.safe_dump(_signed_offgrpo(), sort_keys=False).replace('0.1', "'6e-4'", 1),
                encoding='utf-8',
            )
            with self.assertRaises(LaunchRefused):
                ogp.finalize_draft(str_draft, td_p / 'str.json', code_commit='abc123', pod_id='pod1', fill=FILL)

    def test_scaled_lambda_math_and_nonpositive_refusal(self) -> None:
        res = ogp.compute_offgrpo_scaled_lambda(0.0020, 0.0477)
        self.assertAlmostEqual(res['delta_j_offgrpo'], 0.0457, places=10)
        expected = 6.0e-4 * (0.0457 / 0.1777)
        self.assertAlmostEqual(res['lambda_scaled'], expected, places=12)
        with self.assertRaises(ValueError):
            ogp.compute_offgrpo_scaled_lambda(0.05, 0.05)
        with self.assertRaises(ValueError):
            ogp.compute_offgrpo_scaled_lambda(0.05, 0.01)

    def test_two_sided_scout_gate_classification(self) -> None:
        lam = 1.5e-4
        for c in (0, 3):
            g = ogp.classify_scout_gate(c, current_lambda=lam)
            self.assertEqual(g['decision'], 'trigger-run-b1-lower')
            self.assertFalse(g['authorized_stage3'])
            self.assertEqual(g['next_lambda_regime'], 'run-b1-lower')
            self.assertAlmostEqual(g['next_lambda'], lam / 3.0, places=12)
        for c in (4, 19, 40):
            g = ogp.classify_scout_gate(c, current_lambda=lam)
            self.assertEqual(g['decision'], 'pass')
            self.assertTrue(g['authorized_stage3'])
            self.assertAlmostEqual(g['next_lambda'], lam, places=12)
        for c in (41, 80):
            g = ogp.classify_scout_gate(c, current_lambda=lam)
            self.assertEqual(g['decision'], 'trigger-run-b2-higher')
            self.assertFalse(g['authorized_stage3'])
            self.assertEqual(g['next_lambda_regime'], 'run-b2-higher')
            self.assertAlmostEqual(g['next_lambda'], lam * 3.0, places=12)

    def test_epoch_window_reshuffling_and_checkpoint_storage_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pool_dir = _make_synthetic_pool(td_p / 'pool')
            windows, meta = ogp.load_verified_offline_pool(pool_dir, require_full_512=True)
            self.assertEqual(len(windows), 64)
            self.assertEqual(meta['total_draws'], 4096)
            self.assertGreater(meta['d_const_tokens'], 0.0)

            draft = td_p / 'signed.yaml'
            draft.write_text(yaml.safe_dump(_signed_offgrpo(), sort_keys=False), encoding='utf-8')
            launch_path = ogp.finalize_draft(draft, td_p / 'launch.json', code_commit='abc123', pod_id='pod1', fill=FILL)
            record = ogp.load_launch_record(launch_path, code_commit='abc123')

            plan = ogp.plan_from_pool(
                record, 'sparse-offgrpo-r1-scaled-s42', windows, pool_meta=meta,
                extra_inputs_sha256={'val128_grpo_pool_sha256': 'b' * 64},
            )
            self.assertEqual(len(plan['steps']), 1024)
            self.assertEqual(plan['plan_sha256'], sp.plan_sha256(plan))
            st = rckpt.storage(plan)
            self.assertEqual(st['checkpoints'], 11)
            self.assertEqual(len(rckpt.expected_tensors(plan)), 28 * 5)

            # Epoch 1 preserves pool window order identically
            epoch1_ids = [[q['id'] for q in w] for w in windows]
            self.assertEqual([s['ids'] for s in plan['steps'][:64]], epoch1_ids)
            # Epochs 2..16 cover all 512 unique questions per epoch without duplicates
            all_512 = {qid for w in epoch1_ids for qid in w}
            for e in range(1, 16):
                ep_steps = plan['steps'][e * 64:(e + 1) * 64]
                ep_ids = [qid for s in ep_steps for qid in s['ids']]
                self.assertEqual(len(ep_ids), 512)
                self.assertEqual(set(ep_ids), all_512)
            # Mask phase & LR multiplier contract
            self.assertEqual(plan['steps'][959]['masks'], 'trainable')
            self.assertEqual(plan['steps'][960]['masks'], 'frozen-binary')
            self.assertEqual(plan['steps'][1023]['lr_multiplier'], 0.0)


if __name__ == '__main__':
    unittest.main()
