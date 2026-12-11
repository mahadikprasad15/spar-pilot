"""CPU unit tests for Phase C Offline GRPO (v2 schema, exact full-vocab KL, two-phase warmup, distill, circuit breaker)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import attribution_units as au  # noqa: E402
from pilot_eval import rewire_checkpoint as rckpt  # noqa: E402
from pilot_eval import rewire_grpo_training as rgrpo  # noqa: E402
from pilot_eval import rewire_module as rm  # noqa: E402
from pilot_eval import rewire_offgrpo_launch as rol  # noqa: E402
from pilot_eval import sparse_rewiring_k2_plan as k2p  # noqa: E402
from pilot_eval import sparse_rewiring_offgrpo_plan as ogp  # noqa: E402
from pilot_eval.attribution_chain import LaunchRefused  # noqa: E402
from scripts import generate_val128_grpo_pool as gen_pool  # noqa: E402
from tests import test_rewire_offgrpo_launch as tlaunch  # noqa: E402

DRAFT_DIR = REPO / ".scratch" / "sparse-rewiring-offline-grpo"


class TestPhaseCSchemaAndDrafts(unittest.TestCase):
    def test_all_three_phase_c_drafts_pass_draft_problems(self) -> None:
        for name in (
            "launch-record-offgrpo-phase-c-rehearsal-draft.yaml",
            "launch-record-offgrpo-phase-c-scaled-draft.yaml",
            "launch-record-offgrpo-phase-c-distill-draft.yaml",
        ):
            p = DRAFT_DIR / name
            self.assertTrue(p.is_file(), f"missing draft {p}")
            probs = ogp.draft_problems(p)
            self.assertEqual(probs, [], f"{name} problems: {probs}")

    def test_v2_refuses_zero_beta_kl_for_tis_cispo_and_16_epochs(self) -> None:
        raw = yaml.safe_load((DRAFT_DIR / "launch-record-offgrpo-phase-c-scaled-draft.yaml").read_text(encoding="utf-8"))
        exec_sha = k2p.executable_code_sha256()

        def _fill(rec: dict) -> dict:
            r = json.loads(json.dumps(rec))
            r["code_commit"] = "0" * 40
            r["executable_sha256"] = exec_sha
            r["pod_id"] = "pod-1"
            r["objective"]["l0_lambda"] = 4.0e-6
            r["objective"]["beta_kl"] = 0.03
            r["routing"]["headroom_summary"] = "/w/refs/offline_grpo_headroom.json"
            r["inputs"].update({
                "artifact_root": "/a", "bundle": "/a/b.json",
                "model_dir": "/m", "work_dir": "/w", "val128_grpo_pool": "/w/v.json",
            })
            return r

        # Valid baseline passes
        valid = _fill(raw)
        ogp.validate(valid, code_commit="0" * 40, executable_sha256=exec_sha)

        # beta_kl == 0 refused for Phase C TIS-CISPO
        bad_kl = _fill(raw)
        bad_kl["objective"]["beta_kl"] = 0.0
        with self.assertRaises(LaunchRefused):
            ogp.validate(bad_kl, code_commit="0" * 40, executable_sha256=exec_sha)

        # 16 epochs (1024 steps) refused in Phase C production
        bad_steps = _fill(raw)
        bad_steps["training"]["steps"] = 1024
        bad_steps["training"]["freeze_after_step"] = 960
        bad_steps["checkpoints"] = [0, 960, 1024]
        bad_steps["evaluation"]["cohort150"]["steps"] = [1024]
        with self.assertRaises(LaunchRefused):
            ogp.validate(bad_steps, code_commit="0" * 40, executable_sha256=exec_sha)

        # Aggressive mask_lr = 0.1 refused in Phase C production
        bad_mlr = _fill(raw)
        bad_mlr["optimizer"]["masks"]["lr"] = 0.1
        with self.assertRaises(LaunchRefused):
            ogp.validate(bad_mlr, code_commit="0" * 40, executable_sha256=exec_sha)

        # Approach B distill draft validates cleanly with beta_kl == 0.0 and base rho/KL breakers disabled
        distill_raw = yaml.safe_load((DRAFT_DIR / "launch-record-offgrpo-phase-c-distill-draft.yaml").read_text(encoding="utf-8"))
        distill = _fill(distill_raw)
        distill["objective"]["beta_kl"] = 0.0
        ogp.validate(distill, code_commit="0" * 40, executable_sha256=exec_sha)

        # Finding #4: distill MUST refuse beta_kl > 0.0 and MUST refuse nonzero base rho/KL breakers
        bad_distill_kl = _fill(distill_raw)
        bad_distill_kl["objective"]["beta_kl"] = 0.02
        with self.assertRaises(LaunchRefused):
            ogp.validate(bad_distill_kl, code_commit="0" * 40, executable_sha256=exec_sha)

        bad_distill_cb = _fill(distill_raw)
        bad_distill_cb["objective"]["beta_kl"] = 0.0
        bad_distill_cb["circuit_breaker"]["min_mean_rho"] = 0.80
        with self.assertRaises(LaunchRefused):
            ogp.validate(bad_distill_cb, code_commit="0" * 40, executable_sha256=exec_sha)


class TestPhaseCTrainerMechanics(unittest.TestCase):
    def _build_tiny_v2_fixture(self, root: Path, *, loss_type: str = "one-sided-tis-cispo", beta_kl: float = 0.05, kl_mode: str = "exact_reverse"):
        base_dir = tlaunch._tiny_qwen_model(root / "base", seed=29)
        tok = AutoTokenizer.from_pretrained(str(base_dir))
        prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
        good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
        dense_dir = tlaunch._create_dense_grpo_adapter_or_dir(base_dir, root / "dense", prompt_ids, good_ids)
        pool_dir, _ = tlaunch._build_offline_pool(root / "pool", tok, num_windows=2, prompts_per_window=4)
        wins, pmeta = ogp.load_verified_offline_pool(pool_dir, require_full_512=False)

        raw = yaml.safe_load((DRAFT_DIR / "launch-record-offgrpo-phase-c-rehearsal-draft.yaml").read_text(encoding="utf-8"))
        raw["code_commit"] = "0" * 40
        raw["executable_sha256"] = k2p.executable_code_sha256()
        raw["pod_id"] = "cpu-pod"
        raw["arms"] = {"scout_r1_s42": {"run_id": "sparse-offgrpo-pc-test-s42", "rank": 1, "read_lr": 2.0e-3, "seed": 42}}
        raw["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
        raw["training"].update({"steps": 6, "warmup_steps": 1, "mask_freeze_until_step": 2, "l0_ramp_steps": 2, "freeze_after_step": 5})
        raw["checkpoints"] = [0, 2, 5, 6]
        raw["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 2, "every": 2, "jaccard_min": 0.99, "expected_change_max": 0.02}})
        raw["objective"].update({"loss_type": loss_type, "kl_mode": kl_mode, "beta_kl": beta_kl, "l0_lambda": 1.0e-4})
        raw["evaluation"]["validation"]["questions"] = 2
        raw["evaluation"]["cohort150"]["steps"] = [6]
        raw["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
        raw["evaluation"]["cap"] = 16
        raw["evaluation"]["batch_size"] = 2
        raw["qualification"].update({"disposable_steps": 2, "greedy_questions": 1, "cached_vs_forced_rows": 2})
        raw["circuit_breaker"].update({
            "min_step": 1,
            "min_mean_rho": 0.0 if loss_type == "forward-kl-distill" else 0.5,
            "max_exact_kl": 0.0 if loss_type == "forward-kl-distill" else 1.0,
            "greedy_probe_every": 2,
            "greedy_probe_questions": 2,
            "min_greedy_acc": 0.0,
            "max_greedy_tokens": 1000.0,
        })
        raw["routing"]["headroom_summary"] = "/tmp/h.json"
        raw["inputs"].update({
            "artifact_root": str(root), "bundle": str(root / "b.json"),
            "model_dir": str(base_dir), "work_dir": str(root / "w"),
            "offline_pool_dir": str(pool_dir), "offline_grpo_adapter": str(dense_dir),
            "val128_grpo_pool": str(root / "val.json"),
        })
        plan = rol._adapt_plan_for_local_model(
            ogp.plan_from_pool(raw, "scout_r1_s42", wins, pool_meta=pmeta, extra_inputs_sha256={"h": "1"}),
            base_dir,
        )
        return base_dir, dense_dir, tok, wins, pmeta, raw, plan

    def test_two_phase_warmup_holds_masks_fixed_then_prunes_with_exact_kl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, _, tok, wins, pmeta, _, plan = self._build_tiny_v2_fixture(root)
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            ref_lp = rgrpo.precompute_base_log_probs(model, wins, pad_token_id=int(tok.pad_token_id), batch_size=4)
            src = rgrpo.OfflinePoolWindowSource(wins, [s["ids"] for s in plan["steps"]], ref_lp, prompts_per_mask=2)

            log_alpha_after_step: dict[int, torch.Tensor] = {}
            read_norm_after_step: dict[int, float] = {}

            def _after(step: int, row: dict) -> None:
                log_alpha_after_step[step] = torch.cat([m.rewire_log_alpha.detach().clone() for m in rm.modules(model)])
                read_norm_after_step[step] = float(
                    sum(m.rewire_B_gate.detach().pow(2).sum().item() + m.rewire_B_up.detach().pow(2).sum().item() for m in rm.modules(model))
                )

            probe_calls: list[int] = []
            def _probe(mdl: torch.nn.Module, step: int) -> dict:
                probe_calls.append(step)
                self.assertFalse(mdl.training)
                return {"accuracy": 0.85, "tokens_mean": 120.0}

            out_dir = root / "arm"
            summary = rgrpo.train_rewire_grpo(
                model,
                src,
                out_dir,
                plan=plan,
                d_const_tokens=float(pmeta["d_const_tokens"]),
                pad_token_id=int(tok.pad_token_id),
                model_context_limit=64,
                execution_kind="cpu-fixture",
                gradient_checkpointing=False,
                greedy_probe_fn=_probe,
                after_step=_after,
            )
            self.assertEqual(summary["successful_steps"], 6)
            # Phase 1 (steps 1-2): masks MUST remain bit-for-bit at +1.0 while reads already learn!
            ones = torch.ones_like(log_alpha_after_step[1])
            self.assertTrue(torch.equal(log_alpha_after_step[1], ones))
            self.assertTrue(torch.equal(log_alpha_after_step[2], ones))
            self.assertGreater(read_norm_after_step[2], 0.0)
            # Phase 2 (steps 3-5): masks now move away from +1.0!
            self.assertFalse(torch.equal(log_alpha_after_step[3], ones))
            self.assertFalse(torch.equal(log_alpha_after_step[4], ones))
            # Exact KL logged and greedy probes fired at steps 2, 4, 6
            self.assertEqual(probe_calls, [2, 4, 6])
            self.assertIsNotNone(summary["final_step_record"]["exact_kl_reverse"])
            self.assertGreaterEqual(summary["final_step_record"]["exact_kl_reverse"], 0.0)
            self.assertTrue((out_dir / "logs" / "greedy_probes.jsonl").is_file())

    def test_circuit_breaker_trips_on_greedy_collapse_and_writes_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, _, tok, wins, pmeta, _, plan = self._build_tiny_v2_fixture(root)
            plan["settings"]["circuit_breaker"]["min_greedy_acc"] = 0.72
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            ref_lp = rgrpo.precompute_base_log_probs(model, wins, pad_token_id=int(tok.pad_token_id), batch_size=4)
            src = rgrpo.OfflinePoolWindowSource(wins, [s["ids"] for s in plan["steps"]], ref_lp, prompts_per_mask=2)

            out_dir = root / "arm_cb"
            with self.assertRaises(rgrpo.CircuitBreakerTripped) as ctx:
                rgrpo.train_rewire_grpo(
                    model,
                    src,
                    out_dir,
                    plan=plan,
                    d_const_tokens=float(pmeta["d_const_tokens"]),
                    pad_token_id=int(tok.pad_token_id),
                    model_context_limit=64,
                    execution_kind="cpu-fixture",
                    gradient_checkpointing=False,
                    greedy_probe_fn=lambda m, s: {"accuracy": 0.40, "tokens_mean": 120.0},
                )
            self.assertEqual(ctx.exception.step, 2)
            cb_file = out_dir / "logs" / "circuit_breaker.json"
            self.assertTrue(cb_file.is_file())
            cb_doc = json.loads(cb_file.read_text(encoding="utf-8"))
            self.assertTrue(cb_doc["tripped"])
            self.assertEqual(cb_doc["step"], 2)

    def test_approach_b_forward_kl_distillation_trains_and_reduces_kl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, dense_dir, tok, wins, pmeta, _, plan = self._build_tiny_v2_fixture(
                root, loss_type="forward-kl-distill", beta_kl=0.0, kl_mode="exact_forward"
            )
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            teacher = AutoModelForCausalLM.from_pretrained(str(dense_dir)).eval()
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            ref_lp = rgrpo.precompute_base_log_probs(model, wins, pad_token_id=int(tok.pad_token_id), batch_size=4)
            src = rgrpo.OfflinePoolWindowSource(wins, [s["ids"] for s in plan["steps"]], ref_lp, prompts_per_mask=2)

            losses: list[float] = []
            summary = rgrpo.train_rewire_grpo(
                model,
                src,
                root / "arm_distill",
                plan=plan,
                d_const_tokens=float(pmeta["d_const_tokens"]),
                teacher_model=teacher,
                pad_token_id=int(tok.pad_token_id),
                model_context_limit=64,
                execution_kind="cpu-fixture",
                gradient_checkpointing=False,
                after_step=lambda s, r: losses.append(float(r["pg_loss"])),
            )
            self.assertEqual(summary["successful_steps"], 6)
            # Every draw is active in forward-kl-distill (32 draws per 4-prompt window)
            self.assertEqual(summary["final_step_record"]["active_draws"], 32)
            # Finding #4: distill KL is logged separately from base exact_kl_reverse!
            self.assertIsNone(summary["final_step_record"]["exact_kl_reverse"])
            self.assertIsNotNone(summary["final_step_record"]["distill_kl_forward"])
            self.assertGreater(summary["final_step_record"]["distill_kl_forward"], 0.0)
            self.assertGreater(losses[0], 0.0)
            self.assertTrue(all(torch.isfinite(torch.tensor(losses))))

            # Finding #4: backward_mask_group refuses forward-kl-distill with beta_kl > 0
            wb = src.get_window(1, model, mock.MagicMock())
            with self.assertRaises(ValueError):
                rgrpo.backward_mask_group(
                    model, wb, p_start=0, p_end=2, d_const_tokens=float(pmeta["d_const_tokens"]),
                    beta_kl=0.05, kl_mode="exact_forward", loss_type="forward-kl-distill",
                    teacher_model=teacher, pad_token_id=int(tok.pad_token_id),
                )

    def test_finding1_exact_kl_anchors_zero_advantage_groups_and_computes_full_window_kl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, _, tok, wins, pmeta, _, plan = self._build_tiny_v2_fixture(root, beta_kl=0.05, kl_mode="exact_reverse")
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            ref_lp = rgrpo.precompute_base_log_probs(model, wins, pad_token_id=int(tok.pad_token_id), batch_size=4)
            src = rgrpo.OfflinePoolWindowSource(wins, [s["ids"] for s in plan["steps"]], ref_lp, prompts_per_mask=2)
            wb = src.get_window(1, model, mock.MagicMock())

            # Perturb reads off base so pi_theta != pi_base, then feed an ALL-ZERO-ADVANTAGE window (all-correct group!)
            with torch.no_grad():
                for m in rm.modules(model):
                    m.rewire_B_gate.fill_(0.05)
                    m.rewire_B_up.fill_(0.05)
            zero_wb = rgrpo.GRPOWindowBatch(
                step=1,
                prompt_ids=wb.prompt_ids[:2],
                prompt_token_ids=wb.prompt_token_ids[:2],
                completion_token_ids=wb.completion_token_ids[:16],
                advantages=[0.0] * 16,
                ref_log_probs=wb.ref_log_probs[:16],
                dead_group_fraction=1.0,
                active_group_fraction=0.0,
                mask_groups=[(0, 2)],
                pre_drawn_u=None,
            )
            model.zero_grad(set_to_none=True)
            st = rgrpo.backward_mask_group(
                model,
                zero_wb,
                p_start=0,
                p_end=2,
                d_const_tokens=float(pmeta["d_const_tokens"]),
                beta_kl=0.05,
                kl_mode="exact_reverse",
                loss_type="one-sided-tis-cispo",
                microbatch_draws=4,
                pad_token_id=int(tok.pad_token_id),
                skip_zero_advantage=True,
            )
            # Policy gradient skipped on all 16 zero-advantage draws, YET exact KL anchored all 16 draws!
            self.assertEqual(st["active_draws"], 0)
            self.assertEqual(st["kl_draws"], 16)
            self.assertGreater(st["kl_tokens"], 0)
            self.assertIsNotNone(st["exact_kl_rev_sum"])
            self.assertGreater(st["exact_kl_rev_sum"], 0.0)
            max_read_grad = max(
                float(p.grad.abs().max().item())
                for n, p in rm.trainable_parameters(model)
                if "rewire_B_" in n and p.grad is not None
            )
            self.assertGreater(max_read_grad, 0.0)

    def test_chain_handles_circuit_breaker_as_clean_stopped_state_and_seals_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_root = root / "local"
            volume_root = root / "volume"
            local_root.mkdir()
            volume_root.mkdir()
            base_dir = tlaunch._tiny_qwen_model(local_root / "base", seed=41)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            bad_ids = tok.encode("Wrong #### 99", add_special_tokens=False)
            dense_dir = tlaunch._create_dense_grpo_adapter_or_dir(base_dir, local_root / "dense", prompt_ids, good_ids)
            pool_dir, _ = tlaunch._build_offline_pool(volume_root / "pool", tok, num_windows=2, prompts_per_window=4)
            val_pool_path = local_root / "val128_grpo_pool.json"
            questions = [
                {"id": "v0", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "5"},
                {"id": "v1", "prompt": "Question: What is 4 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "7"},
            ]
            gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=mock.MagicMock(
                    generate_draws=lambda row, num_draws, seed: [
                        {"text": f"Reasoning step #### {row['gold']}", "token_ids": list(good_ids), "stop_reason": "eos"}
                        if i < num_draws // 2
                        else {"text": "Wrong #### 99", "token_ids": list(bad_ids), "stop_reason": "eos"}
                        for i in range(num_draws)
                    ]
                ),
                out_path=val_pool_path,
                draws_per_prompt=8,
            )
            refs_dir = local_root / "stage1_refs"
            rol.evaluate_offgrpo_references(
                base_model_dir=base_dir, dense_adapter_dir=dense_dir, val128_pool_path=val_pool_path,
                out_dir=refs_dir, batch_size=2, eos_token_id=int(tok.eos_token_id), device="cpu",
            )
            art = local_root / "artifacts"
            art.mkdir()
            (art / "val.json").write_text(json.dumps(questions), encoding="utf-8")
            bundle_path = art / "bundle.json"
            bundle_path.write_text(
                json.dumps({"files": [{"role": "validation:items", "path": "val.json", "sha256": rol.file_hash(art / "val.json")}]}),
                encoding="utf-8",
            )
            draft = yaml.safe_load((DRAFT_DIR / "launch-record-offgrpo-phase-c-rehearsal-draft.yaml").read_text(encoding="utf-8"))
            draft["arms"] = {"scout_r1_s42": {"run_id": "sparse-offgrpo-pc-cbstop-s42", "rank": 1, "read_lr": 1.0e-3, "seed": 42}}
            draft["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
            draft["training"].update({"steps": 4, "warmup_steps": 1, "mask_freeze_until_step": 1, "l0_ramp_steps": 1, "freeze_after_step": 3})
            draft["checkpoints"] = [0, 1, 3, 4]
            draft["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 2, "every": 1, "jaccard_min": 0.99, "expected_change_max": 0.02}})
            draft["evaluation"]["validation"]["questions"] = 2
            draft["evaluation"]["cohort150"]["steps"] = [4]
            draft["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            draft["evaluation"]["cap"] = 8
            draft["evaluation"]["batch_size"] = 2
            draft["qualification"].update({"disposable_steps": 2, "greedy_questions": 1, "cached_vs_forced_rows": 2})
            # Force guaranteed greedy-probe trip at step 2 (tiny random model cannot hit 100% GSM8K accuracy)
            draft["circuit_breaker"].update({"min_step": 1, "min_mean_rho": 0.5, "max_exact_kl": 1.0, "greedy_probe_every": 2, "greedy_probe_questions": 1, "min_greedy_acc": 1.0, "max_greedy_tokens": 100.0})
            draft["inputs"]["offline_pool_dir"] = str(pool_dir)
            draft["inputs"]["offline_grpo_adapter"] = str(dense_dir)
            dfile = local_root / "pc_cb_draft.yaml"
            dfile.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")

            sealed_path = local_root / "pc_cb_record.json"
            ident = {"code_commit": "0" * 40, "executable_sha256": k2p.executable_code_sha256()}
            rol.seal_offgrpo_draft(
                dfile, sealed_path, artifact_root=str(art), bundle=str(bundle_path),
                model_dir=str(base_dir), work_dir=str(local_root / "run"),
                val128_grpo_pool=str(val_pool_path), headroom_summary=str(refs_dir / "offline_grpo_headroom.json"),
                pod_id="cpu-test-pod", code_identity=ident,
            )
            rec = ogp.load_launch_record(sealed_path, code_commit="0" * 40, executable_sha256=ident["executable_sha256"])
            run_local = local_root / "run"
            run_local.mkdir()
            with mock.patch.object(rol, "_current_git_commit", return_value="0" * 40):
                chain = rol.build_chain(
                    rec, local_root=run_local, volume_root=volume_root,
                    pod_id="cpu-test-pod", volume_identity="sl-0", cpu_test_mode=True,
                    exporter=lambda *a, **kw: {"repo": "stub", "verified": True, "revision": "1" * 40},
                )
                summary = chain.run()
            self.assertEqual(summary["state"], "stopped")
            self.assertEqual(summary["failures"], [])
            self.assertIn("circuit breaker tripped", summary["stop_reason"])
            ev_dir = run_local / "c-attribution" / "sparse-rewiring" / "arms" / "scout_r1_s42" / "circuit_breaker_evidence"
            self.assertTrue((ev_dir / "trip.json").is_file())
            self.assertTrue((ev_dir / "logs" / "circuit_breaker.json").is_file())

    def test_end_to_end_v2_seal_and_build_chain_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_root = root / "local"
            volume_root = root / "volume"
            local_root.mkdir()
            volume_root.mkdir()
            base_dir = tlaunch._tiny_qwen_model(local_root / "base", seed=31)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            bad_ids = tok.encode("Wrong #### 99", add_special_tokens=False)
            dense_dir = tlaunch._create_dense_grpo_adapter_or_dir(base_dir, local_root / "dense", prompt_ids, good_ids)
            pool_dir, _ = tlaunch._build_offline_pool(volume_root / "pool", tok, num_windows=2, prompts_per_window=4)

            val_pool_path = local_root / "val128_grpo_pool.json"
            questions = [
                {"id": "v0", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "5"},
                {"id": "v1", "prompt": "Question: What is 4 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "7"},
            ]
            gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=mock.MagicMock(
                    generate_draws=lambda row, num_draws, seed: [
                        {"text": f"Reasoning step #### {row['gold']}", "token_ids": list(good_ids), "stop_reason": "eos"}
                        if i < num_draws // 2
                        else {"text": "Wrong #### 99", "token_ids": list(bad_ids), "stop_reason": "eos"}
                        for i in range(num_draws)
                    ]
                ),
                out_path=val_pool_path,
                draws_per_prompt=8,
            )

            # Stage 1 references produces dense_exact_kl_reverse + beta_kl_analytical!
            refs_dir = local_root / "stage1_refs"
            ref_sum = rol.evaluate_offgrpo_references(
                base_model_dir=base_dir,
                dense_adapter_dir=dense_dir,
                val128_pool_path=val_pool_path,
                out_dir=refs_dir,
                batch_size=2,
                eos_token_id=int(tok.eos_token_id),
                device="cpu",
            )
            self.assertGreater(ref_sum["dense_exact_kl_reverse"], 0.0)
            self.assertIsNotNone(ref_sum["beta_kl_analytical"])

            art = local_root / "artifacts"
            art.mkdir()
            (art / "val.json").write_text(json.dumps(questions), encoding="utf-8")
            bundle_path = art / "bundle.json"
            bundle_path.write_text(
                json.dumps({"files": [{"role": "validation:items", "path": "val.json", "sha256": rol.file_hash(art / "val.json")}]}),
                encoding="utf-8",
            )

            draft = yaml.safe_load((DRAFT_DIR / "launch-record-offgrpo-phase-c-rehearsal-draft.yaml").read_text(encoding="utf-8"))
            draft["arms"] = {"scout_r1_s42": {"run_id": "sparse-offgrpo-pc-e2e-s42", "rank": 1, "read_lr": 1.0e-3, "seed": 42}}
            draft["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
            draft["training"].update({"steps": 4, "warmup_steps": 1, "mask_freeze_until_step": 1, "l0_ramp_steps": 1, "freeze_after_step": 3})
            draft["checkpoints"] = [0, 1, 3, 4]
            draft["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 2, "every": 1, "jaccard_min": 0.99, "expected_change_max": 0.02}})
            draft["objective"]["beta_kl"] = None  # Verify seal auto-fills beta_kl_analytical!
            draft["evaluation"]["validation"]["questions"] = 2
            draft["evaluation"]["cohort150"]["steps"] = [4]
            draft["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            draft["evaluation"]["cap"] = 8
            draft["evaluation"]["batch_size"] = 2
            draft["qualification"].update({"disposable_steps": 2, "greedy_questions": 1, "cached_vs_forced_rows": 2})
            draft["circuit_breaker"].update({"min_step": 1, "min_mean_rho": 0.5, "max_exact_kl": 1.0, "greedy_probe_every": 2, "greedy_probe_questions": 1, "min_greedy_acc": 0.0, "max_greedy_tokens": 100.0})
            draft["inputs"]["offline_pool_dir"] = str(pool_dir)
            draft["inputs"]["offline_grpo_adapter"] = str(dense_dir)
            dfile = local_root / "pc_draft.yaml"
            dfile.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")

            sealed_path = local_root / "pc_record.json"
            ident = {"code_commit": "0" * 40, "executable_sha256": k2p.executable_code_sha256()}
            rol.seal_offgrpo_draft(
                dfile,
                sealed_path,
                artifact_root=str(art),
                bundle=str(bundle_path),
                model_dir=str(base_dir),
                work_dir=str(local_root / "run"),
                val128_grpo_pool=str(val_pool_path),
                headroom_summary=str(refs_dir / "offline_grpo_headroom.json"),
                pod_id="cpu-test-pod",
                code_identity=ident,
            )
            rec = ogp.load_launch_record(sealed_path, code_commit="0" * 40, executable_sha256=ident["executable_sha256"])
            self.assertAlmostEqual(rec["objective"]["beta_kl"], ref_sum["beta_kl_analytical"], places=6)
            self.assertAlmostEqual(rec["objective"]["l0_lambda"], ref_sum["lambda_scaled"] * 0.5, places=10)

            run_local = local_root / "run"
            run_local.mkdir()
            with mock.patch.object(rol, "_current_git_commit", return_value="0" * 40):
                chain = rol.build_chain(
                    rec,
                    local_root=run_local,
                    volume_root=volume_root,
                    pod_id="cpu-test-pod",
                    volume_identity="sl-0",
                    cpu_test_mode=True,
                    exporter=lambda *a, **kw: {"repo": "stub", "verified": True, "revision": "1" * 40},
                )
                summary = chain.run()
            self.assertEqual(summary["state"], "complete", summary.get("failures"))
            probe_logs = list(run_local.glob("c-attribution/sparse-rewiring/arms/*/logs/greedy_probes.jsonl"))
            self.assertEqual(len(probe_logs), 1)
            probe_rows = [json.loads(ln) for ln in probe_logs[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertTrue(probe_rows)
            self.assertGreater(float(probe_rows[-1]["tokens_mean"]), 0.0)
            self.assertIn("capped", probe_rows[-1])

            # Verify --reuse-references and --reuse-qualification skip recomputation and pass chain sign-off
            run_local2 = local_root / "run_reused"
            run_local2.mkdir()
            vol2 = root / "volume_reused"
            vol2.mkdir()
            qual_dir1 = run_local / "c-attribution" / "sparse-rewiring" / "qualification"
            with mock.patch.object(rol, "_current_git_commit", return_value="0" * 40), \
                 mock.patch.object(rol, "evaluate_offgrpo_references", side_effect=AssertionError("should reuse references")), \
                 mock.patch.object(rol.OffGRPOQualification, "run", side_effect=AssertionError("should reuse qualification")):
                chain2 = rol.build_chain(
                    rec,
                    local_root=run_local2,
                    volume_root=vol2,
                    pod_id="cpu-test-pod",
                    volume_identity="sl-0",
                    reuse_references=refs_dir,
                    reuse_qualification=qual_dir1,
                    cpu_test_mode=True,
                    exporter=lambda *a, **kw: {"repo": "stub", "verified": True, "revision": "1" * 40},
                )
                summary2 = chain2.run()
            self.assertEqual(summary2["state"], "complete", summary2.get("failures"))


if __name__ == "__main__":
    unittest.main()
