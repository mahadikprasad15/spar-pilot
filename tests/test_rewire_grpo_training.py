"""CPU unit tests for One-Sided TIS-CISPO sparse-rewiring GRPO trainer (``rewire_grpo_training``)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import grpo_algorithm as ga
from pilot_eval import hard_concrete as hc
from pilot_eval import offline_grpo_diagnostics as ogd
from pilot_eval import rewire_checkpoint as rckpt
from pilot_eval import rewire_grpo_training as rgt
from pilot_eval import rewire_module as rm
from pilot_eval import sft_backend as sb
from pilot_eval import sparse_rewiring_offgrpo_plan as ogp
from pilot_eval import sparse_rewiring_plan as sp

FIXTURE_CONFIG = Path(__file__).resolve().parent / 'fixtures' / 'rewire' / 'config.json'


def _tiny_qwen2(seed: int = 17, *, install_rewire: bool = True, rank: int = 1) -> Qwen2ForCausalLM:
    cfg_dict = json.loads(FIXTURE_CONFIG.read_text(encoding='utf-8'))
    cfg_dict.update(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        torch_dtype='float32',
    )
    cfg = Qwen2Config(**cfg_dict)
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg).to(dtype=torch.float32)
    model.config._attn_implementation = 'eager'
    if install_rewire:
        rm.install(model, rank=rank, seed=42)
    return model


def _make_pool_windows(*, num_windows: int = 2, prompts_per_window: int = 8, include_dead: bool = True) -> list[list[dict]]:
    windows = []
    for w_idx in range(num_windows):
        win = []
        for p_idx in range(prompts_per_window):
            qid = f'q:{w_idx}:{p_idx}'
            prompt_ids = [3 + (p_idx % 4), 4 + (w_idx % 3), 5 + p_idx]
            draws = []
            for d_idx in range(8):
                comp_len = 2 + ((p_idx + d_idx) % 4)
                comp_ids = [10 + ((p_idx + d_idx + t) % 20) for t in range(comp_len - 1)] + [2]
                if include_dead and p_idx in (0, 4):
                    reward = 0
                elif include_dead and p_idx == 7:
                    reward = 1
                else:
                    reward = 1 if d_idx in (1, 3, 6) else 0
                draws.append({
                    'group_id': qid,
                    'draw_index': d_idx,
                    'draw_id': f'{qid}:draw:{d_idx}',
                    'generated_token_ids': comp_ids,
                    'completion_mask': [1] * len(comp_ids),
                    'reward_v3': reward,
                    'capped': False,
                    'stop_reason': 'eos',
                })
            win.append({'id': qid, 'input_ids': prompt_ids, 'draws': draws})
        windows.append(win)
    return windows


def _tiny_grpo_plan(
    windows: list[list[dict]],
    *,
    read_lr: float = 1.5e-3,
    l0_lambda: float = 1.0e-4,
    total_steps: int = 4,
    warmup: int = 2,
    freeze: int = 2,
    checkpoints: list[int] = (0, 2, 4),
    prompts_per_mask: int = 4,
) -> tuple[dict, float]:
    epoch1_ids = [[q['id'] for q in w] for w in windows]
    order = ogp.build_epoch_windows(epoch1_ids, total_steps=total_steps, data_order_base=42)
    d_const = sum(
        sum(len(d['generated_token_ids']) for q in w for d in q['draws'])
        for w in windows
    ) / len(windows)
    steps = []
    for s, ids in enumerate(order, start=1):
        steps.append({
            'step': s,
            'epoch': (s - 1) // len(windows) + 1,
            'ids': ids,
            'batch_size': len(ids),
            'mask_groups': sp._groups(len(ids), prompts_per_mask),
            'lr_multiplier': sp.lr_multiplier(s, warmup=warmup, total=total_steps),
            'masks': 'trainable' if s <= freeze else 'frozen-binary',
        })
    plan = {
        'schema': ogp.PLAN_SCHEMA,
        'arm': 'sparse-offgrpo-r1-test',
        'run_id': 'tiny-offgrpo-r1',
        'rank': 1,
        'read_lr': read_lr,
        'd_const_tokens': float(d_const),
        'checkpoints': list(checkpoints),
        'validation_steps': [2, 4],
        'gate_snapshot_steps': [2, 4],
        'settings': {
            'model': {'layers': 2, 'hidden': 16, 'intermediate': 32, 'parts': ['gate', 'up']},
            'training': {'steps': total_steps, 'warmup_steps': warmup, 'freeze_after_step': freeze},
            'objective': {'l0_lambda': l0_lambda, 'tis_cap': 2.0, 'beta_kl': 0.0},
            'hard_concrete': {'beta': hc.BETA, 'gamma': hc.GAMMA, 'zeta': hc.ZETA, 'log_alpha_init': 1.0},
            'seeds': {'mask_noise': 1042, 'read_init_base': 42, 'data_order_base': 42},
            'data': {'prompts_per_mask': prompts_per_mask, 'microbatch_draws': 4},
            'runtime': {'gradient_checkpointing': 'non-reentrant'},
            'storage': {
                'checkpoint_contents': ['read_factors', 'log_alpha', 'seal'],
                'optimizer_state': 'none',
                'interruption': 'restart-from-step-0',
            },
        },
        'optimizer': {
            'reads': {'lr': read_lr, 'betas': [0.9, 0.99], 'eps': 1e-8, 'weight_decay': 0.0, 'clip_norm': 1.0},
            'masks': {'lr': 0.1, 'betas': [0.9, 0.99], 'eps': 1e-8, 'weight_decay': 0.0},
        },
        'steps': steps,
    }
    plan['checkpoint_bytes'] = rckpt.payload_bytes(plan)
    plan['plan_sha256'] = sp.plan_sha256(plan)
    return plan, float(d_const)


class TestRewireGRPOTraining(unittest.TestCase):
    def test_step1_tis_cispo_matches_independent_fp64_and_offline_push(self) -> None:
        windows = _make_pool_windows(num_windows=1, include_dead=True)
        model = _tiny_qwen2(seed=17, rank=1)
        ref_log_probs = rgt.precompute_base_log_probs(model, windows, pad_token_id=0, batch_size=4)
        self.assertEqual(len(ref_log_probs), 64)

        # Build independent FP64/per-sequence push on reads at step 1 (rho == 1.0 -> w == 1.0)
        win = windows[0]
        prompts = [q['input_ids'] for q in win]
        completions = [d['generated_token_ids'] for q in win for d in q['draws']]
        effective = [0.0 if d['capped'] else float(d['reward_v3']) for q in win for d in q['draws']]
        advantages = ga.group_advantages(effective)
        d_const = float(sum(len(c) for c in completions))
        read_names = [n for n, _ in rm.trainable_parameters(model) if not n.endswith('rewire_log_alpha')]

        # Step-1 parity against independent_push under deterministic gate (matches model.eval / rm.off at rho=1)
        # AND under stochastic SharedMaskCache per mask group.
        rm.set_gate(model, None)
        expected_push = ogd.independent_push(model, prompts, completions, advantages, read_names)
        expected_grad = -expected_push

        # 1a: Deterministic-gate TIS-CISPO matches independent_push identically
        plan, _ = _tiny_grpo_plan(windows, l0_lambda=0.0, total_steps=1, warmup=1, freeze=1, checkpoints=[0, 1])
        src = rgt.OfflinePoolWindowSource(windows, [s['ids'] for s in plan['steps']], ref_log_probs, prompts_per_mask=4)
        cache = hc.SharedMaskCache(seed=1042, group_size=4, device='cpu')
        wb = src.get_window(1, model, cache)
        model.zero_grad(set_to_none=True)
        for p_start, p_end in wb.mask_groups:
            rgt.backward_mask_group(
                model,
                wb,
                p_start=p_start,
                p_end=p_end,
                d_const_tokens=d_const,
                tis_cap=2.0,
                beta_kl=0.0,
                microbatch_draws=4,
                pad_token_id=0,
                skip_zero_advantage=True,
            )
        by_name = dict(model.named_parameters())
        actual_det_grad = torch.cat([by_name[n].grad.detach().reshape(-1).cpu().double() for n in read_names])
        torch.testing.assert_close(actual_det_grad, expected_grad, atol=1e-6, rtol=1e-5)

        # 1b: Stochastic SharedMaskCache TIS-CISPO matches per-group independent_push with same cached u
        rm.set_gate(model, cache.gate)
        layer_shapes = {m.layer: tuple(m.rewire_log_alpha.shape) for m in rm.modules(model)}
        expected_stoch = torch.zeros_like(expected_grad)
        cache.begin_step(1, len(wb.prompt_ids))
        for p_start, p_end in wb.mask_groups:
            u_draw = cache.draw_group(layer_shapes, dtype=torch.float32)
            cache.set_group_u(u_draw)
            sub_prompts = prompts[p_start:p_end]
            sub_comps = completions[p_start * 8:p_end * 8]
            sub_advs = advantages[p_start * 8:p_end * 8]
            # Scale independent_push (which divides by sum(len(sub_comps))) to window d_const
            sub_tok = sum(len(c) for c in sub_comps)
            sub_push = ogd.independent_push(model, sub_prompts, sub_comps, sub_advs, read_names)
            expected_stoch += -sub_push * (sub_tok / d_const)
        cache.clear()

        cache2 = hc.SharedMaskCache(seed=1042, group_size=4, device='cpu')
        rm.set_gate(model, cache2.gate)
        model.zero_grad(set_to_none=True)
        cache2.begin_step(1, len(wb.prompt_ids))
        for p_start, p_end in wb.mask_groups:
            cache2.draw_group(layer_shapes, dtype=torch.float32)
            rgt.backward_mask_group(
                model,
                wb,
                p_start=p_start,
                p_end=p_end,
                d_const_tokens=d_const,
                tis_cap=2.0,
                beta_kl=0.0,
                microbatch_draws=4,
                pad_token_id=0,
                skip_zero_advantage=True,
            )
        actual_stoch_grad = torch.cat([by_name[n].grad.detach().reshape(-1).cpu().double() for n in read_names])
        torch.testing.assert_close(actual_stoch_grad, expected_stoch, atol=1e-6, rtol=1e-5)

    def test_no_clipped_silence_on_winners_past_cap(self) -> None:
        windows = _make_pool_windows(num_windows=1, include_dead=False)
        model = _tiny_qwen2(seed=21, rank=1)
        # Non-zero read factors so log_alpha receives signal
        with torch.no_grad():
            for mod in rm.modules(model):
                mod.rewire_B_gate.fill_(0.05)
                mod.rewire_B_up.fill_(0.05)
        ref_log_probs = rgt.precompute_base_log_probs(model, windows, pad_token_id=0, batch_size=8)
        # Shift ref_log_probs down by log(5.0) so rho = 5.0 > tis_cap = 2.0 everywhere
        shifted_ref = {k: [v - math.log(5.0) for v in vals] for k, vals in ref_log_probs.items()}
        src = rgt.OfflinePoolWindowSource(windows, [[q['id'] for q in windows[0]]], shifted_ref, prompts_per_mask=4)
        cache = hc.SharedMaskCache(seed=1042, group_size=4, device='cpu')
        rm.set_gate(model, cache.gate)
        layer_shapes = {m.layer: tuple(m.rewire_log_alpha.shape) for m in rm.modules(model)}
        wb = src.get_window(1, model, cache)
        d_const = float(sum(len(c) for c in wb.completion_token_ids))

        model.zero_grad(set_to_none=True)
        cache.begin_step(1, len(wb.prompt_ids))
        stats = []
        for p_start, p_end in wb.mask_groups:
            cache.draw_group(layer_shapes, dtype=torch.float32)
            stats.append(
                rgt.backward_mask_group(
                    model, wb, p_start=p_start, p_end=p_end, d_const_tokens=d_const,
                    tis_cap=2.0, beta_kl=0.0, microbatch_draws=4, pad_token_id=0, skip_zero_advantage=True,
                )
            )
        mask_grads = [m.rewire_log_alpha.grad.detach().clone() for m in rm.modules(model)]
        self.assertTrue(any(torch.norm(g).item() > 1e-6 for g in mask_grads))
        self.assertAlmostEqual(sum(s['upper_clip_tokens'] for s in stats) / sum(s['active_tokens'] for s in stats), 1.0, places=5)

    def test_bounded_negative_advantages_across_20_epochs(self) -> None:
        # 1) Exact gradient attenuation on losing tokens when pi << mu:
        #    When log_p is 6 nats below log_mu (rho = exp(-6) ~= 0.00248), One-Sided TIS-CISPO
        #    scales gradient norm by exact rho while unweighted DAPO keeps 100% full gradient norm.
        model = _tiny_qwen2(seed=7, rank=1)
        with torch.no_grad():
            for m in rm.modules(model):
                m.rewire_B_gate.fill_(0.05)
                m.rewire_B_up.fill_(0.05)
        rm.set_gate(model, None)
        ids = torch.tensor([[3, 4, 5, 6, 2]], dtype=torch.long)
        targets = ids[:, 1:]

        def _grad_norm_for(log_mu_tensor: torch.Tensor, *, use_tis: bool) -> float:
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            log_p = logits.log_softmax(-1).gather(-1, targets[:, :, None]).squeeze(-1)
            if use_tis:
                rho = torch.exp((log_p - log_mu_tensor).clamp(-30.0, 30.0))
                w = torch.clamp(rho, max=2.0).detach()
            else:
                w = torch.ones_like(log_p)
            loss = -(w * (-1.0) * log_p).mean()
            loss.backward()
            return math.sqrt(
                sum(float(p.grad.square().sum()) for p in model.parameters() if p.requires_grad and p.grad is not None)
            )

        with torch.no_grad():
            log_p0 = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float().log_softmax(-1).gather(
                -1, targets[:, :, None]
            ).squeeze(-1)
        shift = 6.0
        gn_unw = _grad_norm_for(log_p0 + shift, use_tis=False)
        gn_tis = _grad_norm_for(log_p0 + shift, use_tis=True)
        self.assertAlmostEqual(gn_tis / gn_unw, math.exp(-shift), places=5)

        # 2) Multi-step negative-advantage training stays finite with bounded TIS surrogate
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2, foreach=False)
        for _ in range(20):
            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            log_p = logits.log_softmax(-1).gather(-1, targets[:, :, None]).squeeze(-1)
            rho = torch.exp((log_p - log_p0).clamp(-30.0, 30.0))
            w = torch.clamp(rho, max=2.0).detach()
            loss = -(w * (-1.0) * log_p).mean()
            loss.backward()
            opt.step()
        self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad))
        self.assertGreaterEqual(float((-rho).mean().item()), -2.0)

    def test_zero_advantage_skip_batched_vs_singleton_and_checkpointing_parity(self) -> None:
        windows = _make_pool_windows(num_windows=1, include_dead=True)
        base = _tiny_qwen2(seed=29, rank=1)
        with torch.no_grad():
            for m in rm.modules(base):
                m.rewire_B_gate.normal_(0.0, 0.05)
                m.rewire_B_up.normal_(0.0, 0.05)
        ref_log_probs = rgt.precompute_base_log_probs(base, windows, pad_token_id=0, batch_size=4)
        base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}

        def _grads_for(microbatch_draws: int, skip_zero: bool, grad_ckpt: bool) -> torch.Tensor:
            m = _tiny_qwen2(seed=29, rank=1)
            m.load_state_dict(base_sd)
            if grad_ckpt:
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                m.config.use_cache = False
            cache = hc.SharedMaskCache(seed=1042, group_size=4, device='cpu')
            rm.set_gate(m, cache.gate)
            src = rgt.OfflinePoolWindowSource(windows, [[q['id'] for q in windows[0]]], ref_log_probs, prompts_per_mask=4)
            wb = src.get_window(1, m, cache)
            d_const = float(sum(len(c) for c in wb.completion_token_ids))
            layer_shapes = {mod.layer: tuple(mod.rewire_log_alpha.shape) for mod in rm.modules(m)}
            m.zero_grad(set_to_none=True)
            cache.begin_step(1, len(wb.prompt_ids))
            for p_start, p_end in wb.mask_groups:
                cache.draw_group(layer_shapes, dtype=torch.float32)
                rgt.backward_mask_group(
                    m, wb, p_start=p_start, p_end=p_end, d_const_tokens=d_const,
                    tis_cap=2.0, beta_kl=0.0, microbatch_draws=microbatch_draws,
                    pad_token_id=0, skip_zero_advantage=skip_zero,
                )
            return torch.cat([p.grad.detach().reshape(-1) for _, p in rm.trainable_parameters(m)])

        g_ref = _grads_for(1, False, False)
        g_skip = _grads_for(1, True, False)
        g_batch = _grads_for(4, True, False)
        g_ckpt = _grads_for(4, True, True)
        torch.testing.assert_close(g_skip, g_ref, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(g_batch, g_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_ckpt, g_batch, atol=1e-6, rtol=1e-5)

    def test_pre_drawn_u_seam_hardening_base_integrity_and_restart_determinism(self) -> None:
        windows = _make_pool_windows(num_windows=2, include_dead=True)
        plan, d_const = _tiny_grpo_plan(windows, total_steps=4, warmup=2, freeze=2, checkpoints=[0, 2, 4])
        base_ref = _tiny_qwen2(seed=33, rank=1)
        ref_log_probs = rgt.precompute_base_log_probs(base_ref, windows, pad_token_id=0, batch_size=4)
        base_hash = sb.frozen_weight_hash(base_ref, trained=rm.is_rewire_parameter)

        class _PreDrawnUOfflineSource(rgt.OfflinePoolWindowSource):
            def __init__(self, *args, u_draws: dict[int, list[dict[int, torch.Tensor]]], **kwargs):
                super().__init__(*args, **kwargs)
                self._u_draws = u_draws

            def get_window(self, step: int, model: torch.nn.Module, mask_cache: hc.SharedMaskCache) -> rgt.GRPOWindowBatch:
                wb = super().get_window(step, model, mask_cache)
                wb.pre_drawn_u = self._u_draws[step]
                return wb

        def _run_once(out_dir: Path, *, use_pre_drawn: bool = False) -> tuple[dict, list[dict]]:
            model = _tiny_qwen2(seed=33, rank=1)
            sink = rckpt.CheckpointSink(out_dir, plan, runtime_sha256='rt-test', code_commit='c0ffee')
            if use_pre_drawn:
                tmp_cache = hc.SharedMaskCache(seed=1042, group_size=4, device='cpu')
                shapes = {m.layer: tuple(m.rewire_log_alpha.shape) for m in rm.modules(model)}
                u_map = {}
                for s in range(1, 3):
                    tmp_cache.begin_step(s, 8)
                    u_map[s] = [tmp_cache.draw_group(shapes, dtype=torch.float32) for _ in range(2)]
                for s in range(3, 5):
                    u_map[s] = []
                src: rgt.GRPOWindowSource = _PreDrawnUOfflineSource(
                    windows, [s['ids'] for s in plan['steps']], ref_log_probs, prompts_per_mask=4, u_draws=u_map
                )
            else:
                src = rgt.OfflinePoolWindowSource(
                    windows, [s['ids'] for s in plan['steps']], ref_log_probs, prompts_per_mask=4
                )
            res = rgt.train_rewire_grpo(
                model,
                src,
                out_dir,
                plan=plan,
                d_const_tokens=d_const,
                sink=sink,
                microbatch_draws=4,
                pad_token_id=0,
                model_context_limit=64,
                expected_base_sha256=base_hash,
                execution_kind='cpu-fixture',
                gradient_checkpointing=True,
                val_fn=lambda m, _s: rgt.evaluate_tis_surrogate(m, windows[:1], ref_log_probs, pad_token_id=0),
            )
            steps = [json.loads(line) for line in (out_dir / 'logs' / 'steps.jsonl').read_text().splitlines() if line]
            return res, steps

        with tempfile.TemporaryDirectory() as td:
            d1, d2, d3 = Path(td) / 'r1', Path(td) / 'r2', Path(td) / 'r3'
            res1, steps1 = _run_once(d1, use_pre_drawn=False)
            res2, steps2 = _run_once(d2, use_pre_drawn=False)
            res3, steps3 = _run_once(d3, use_pre_drawn=True)

            self.assertTrue(res1['frozen'])
            self.assertEqual(res1['base_sha256_before'], base_hash)
            self.assertEqual(res1['base_sha256_after'], base_hash)
            self.assertTrue((d1 / 'hardening.json').is_file())
            self.assertEqual(steps1, steps2)
            self.assertEqual(steps1, steps3)
            # Final log_alpha strictly binary {+20, -20}
            final_eval_model = _tiny_qwen2(seed=33, rank=1)
            rckpt.load_into(
                final_eval_model,
                rckpt.checkpoint_dir(d1, 4),
                plan,
                runtime_sha256='rt-test',
                code_commit='c0ffee',
            )
            for mod in rm.modules(final_eval_model):
                z = hc.deterministic_gate(mod.rewire_log_alpha)
                self.assertTrue(bool(((z == 0.0) | (z == 1.0)).all().item()))

    def test_length_sorted_chunking_reduces_padding_and_matches_singleton(self) -> None:
        torch.use_deterministic_algorithms(True)
        model = _tiny_qwen2(seed=41, rank=1)
        for mod in rm.modules(model):
            with torch.no_grad():
                mod.rewire_B_gate.fill_(0.02)
                mod.rewire_B_up.fill_(-0.015)

        # Build a skewed window alternating short (len 4) and long (len 28) completions.
        prompt = [5, 6, 7]
        win = []
        for p_idx in range(4):
            qid = f'skew:{p_idx}'
            draws = []
            for d_idx in range(8):
                comp_len = 28 if (d_idx % 2 == 0) else 4
                draws.append({
                    'group_id': qid,
                    'draw_index': d_idx,
                    'draw_id': f'{qid}:draw:{d_idx}',
                    'generated_token_ids': [10 + ((p_idx + d_idx + t) % 20) for t in range(comp_len)],
                    'completion_mask': [1] * comp_len,
                    'reward_v3': 1 if d_idx < 4 else 0,
                    'capped': False,
                    'stop_reason': 'eos',
                    'origin': 'test-skew',
                    'seed': d_idx,
                })
            win.append({'id': qid, 'prompt': qid, 'gold': '1', 'input_ids': list(prompt), 'draws': draws})

        # Verify precompute_base_log_probs matches batch_size=1 and preserves key order.
        ref_b1 = rgt.precompute_base_log_probs(model, [win], pad_token_id=0, batch_size=1)
        ref_b4 = rgt.precompute_base_log_probs(model, [win], pad_token_id=0, batch_size=4)
        self.assertEqual(list(ref_b1.keys()), list(ref_b4.keys()))
        for did in ref_b1:
            for a, b in zip(ref_b1[did], ref_b4[did]):
                self.assertAlmostEqual(a, b, places=5)

        # Verify evaluate_tis_surrogate matches batch_size=1 and pads strictly less than unsorted.
        padded_tokens = 0
        orig_pad = rgt._right_pad_sequences

        def _counting_pad(items, *, pad_token_id, device):
            nonlocal padded_tokens
            ids, att, pos, spans = orig_pad(items, pad_token_id=pad_token_id, device=device)
            padded_tokens += int((att == 0).sum().item())
            return ids, att, pos, spans

        ev_b1 = rgt.evaluate_tis_surrogate(model, [win], ref_b1, pad_token_id=0, batch_size=1)
        rgt._right_pad_sequences = _counting_pad
        try:
            ev_b4 = rgt.evaluate_tis_surrogate(model, [win], ref_b1, pad_token_id=0, batch_size=4)
        finally:
            rgt._right_pad_sequences = orig_pad
        self.assertAlmostEqual(ev_b1['tis_surrogate'], ev_b4['tis_surrogate'], places=5)
        self.assertAlmostEqual(ev_b1['kl_k3'], ev_b4['kl_k3'], places=5)
        # Sorted alternating [4, 28] chunks of 4 have 0 pad tokens (vs. 16 * 24 = 384 unsorted).
        self.assertEqual(padded_tokens, 0)

        # Verify backward_mask_group with microbatch_draws=4 matches microbatch_draws=1 gradients.
        src = rgt.OfflinePoolWindowSource([win], [[q['id'] for q in win]], ref_b1, prompts_per_mask=4)
        shapes = {m.layer: tuple(m.rewire_log_alpha.shape) for m in rm.modules(model)}
        wb = src.get_window(1, model, hc.SharedMaskCache(seed=1042, group_size=4, device=torch.device('cpu')))

        def _grads_for(mb: int) -> tuple[float, list[torch.Tensor]]:
            cache = hc.SharedMaskCache(seed=1042, group_size=4, device=torch.device('cpu'))
            rm.set_gate(model, cache.gate)
            model.zero_grad(set_to_none=True)
            cache.begin_step(1, len(wb.prompt_ids))
            cache.draw_group(shapes, dtype=torch.float32)
            st = rgt.backward_mask_group(
                model, wb, p_start=0, p_end=len(wb.prompt_ids),
                d_const_tokens=100.0, microbatch_draws=mb, pad_token_id=0,
            )
            cache.clear()
            return st['pg_loss'], [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

        loss_1, grads_1 = _grads_for(1)
        loss_4, grads_4 = _grads_for(4)
        self.assertAlmostEqual(loss_1, loss_4, places=5)
        self.assertEqual(len(grads_1), len(grads_4))
        for g1, g4 in zip(grads_1, grads_4):
            self.assertTrue(torch.allclose(g1, g4, atol=1e-5, rtol=1e-4))


if __name__ == '__main__':
    unittest.main()
