"""CPU tests for Stage-1 val128 pool generation and Offline GRPO sparse rewiring launcher."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen2Config

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    LoraConfig = None
    get_peft_model = None

from pilot_eval import c_attribution_chain as cc
from pilot_eval import rewire_chain as rc
from pilot_eval import rewire_launch as rl
from pilot_eval import rewire_offgrpo_launch as rol
from pilot_eval import sparse_rewiring_k2_plan as k2p
from pilot_eval import sparse_rewiring_offgrpo_plan as ogp
from scripts import generate_val128_grpo_pool as gen_pool


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return _sha256_bytes(raw)


def _tiny_tokenizer(out_dir: Path) -> PreTrainedTokenizerFast:
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "Question:": 3,
        "What": 4,
        "is": 5,
        "2": 6,
        "+": 7,
        "3": 8,
        "?": 9,
        "Answer:": 10,
        "Reasoning": 11,
        "step": 12,
        "####": 13,
        "5": 14,
        "4": 15,
        "7": 16,
        "9": 17,
        "10": 18,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    fast.save_pretrained(str(out_dir))
    return AutoTokenizer.from_pretrained(str(out_dir))


def _tiny_qwen_model(out_dir: Path, *, seed: int = 0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    _tiny_tokenizer(out_dir)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )
    model = AutoModelForCausalLM.from_config(cfg)
    model.save_pretrained(str(out_dir))
    return out_dir


def _build_offline_pool(
    pool_dir: Path,
    tok: PreTrainedTokenizerFast,
    *,
    num_windows: int = 4,
    prompts_per_window: int = 4,
) -> tuple[Path, str]:
    pool_dir.mkdir(parents=True, exist_ok=True)
    windows: list[list[dict]] = []
    prompt_text = "Question: What is 2 + 3 ? Answer:"
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    good_resp = tok.encode("Reasoning step #### 5", add_special_tokens=False)
    bad_resp = tok.encode("Reasoning step #### 4", add_special_tokens=False)

    for w_idx in range(num_windows):
        win_rows = []
        for p_local in range(prompts_per_window):
            gid = f"w{w_idx:03d}_p{p_local}"
            draws = []
            for d_idx in range(8):
                # Alternate correct and wrong so advantages are non-zero.
                correct = (d_idx % 2 == 0)
                gen_ids = list(good_resp if correct else bad_resp)
                draws.append(
                    {
                        "group_id": gid,
                        "draw_id": f"{gid}:draw:{d_idx}",
                        "draw_index": d_idx,
                        "generated_token_ids": gen_ids,
                        "completion_mask": [1] * len(gen_ids),
                        "reward_v3": 1 if correct else 0,
                        "capped": False,
                    }
                )
            win_rows.append(
                {
                    "id": gid,
                    "prompt": prompt_text,
                    "input_ids": list(prompt_ids),
                    "gold": "5",
                    "draws": draws,
                }
            )
        windows.append(win_rows)

    pool_file = pool_dir / "windows.json"
    pool_file.write_text(json.dumps(windows, indent=2), encoding="utf-8")

    pool_sha = _sha256_file(pool_file)
    handoff = {
        "protocol": "offline-grpo-pool-handoff-v1",
        "window_count": num_windows,
        "prompts_per_window": prompts_per_window,
        "draws_per_prompt": 8,
        "windows_sha256": pool_sha,
    }
    handoff_bytes = json.dumps(handoff, indent=2, sort_keys=True).encode("utf-8")
    (pool_dir / "handoff.json").write_bytes(handoff_bytes)
    return pool_dir, _sha256_bytes(handoff_bytes)


def _create_dense_grpo_adapter_or_dir(base_dir: Path, adapter_dir: Path, prompt_ids: list[int], good_ids: list[int]) -> Path:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    seq = torch.tensor([prompt_ids + good_ids], dtype=torch.long)
    labels = torch.full_like(seq, -100)
    labels[0, len(prompt_ids):] = torch.tensor(good_ids, dtype=torch.long)

    def _nudge_towards_good(m: torch.nn.Module) -> None:
        m.train()
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=5e-2)
        for _ in range(3):
            opt.zero_grad()
            loss = m(input_ids=seq, labels=labels).loss
            loss.backward()
            opt.step()
        m.eval()

    if LoraConfig is not None and get_peft_model is not None:
        base_model = AutoModelForCausalLM.from_pretrained(str(base_dir))
        lcfg = LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["q_proj", "v_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, lcfg)
        _nudge_towards_good(peft_model)
        peft_model.save_pretrained(str(adapter_dir))
        return adapter_dir

    # Fallback when peft is unavailable in fastai-env: save a perturbed CausalLM checkpoint.
    model = AutoModelForCausalLM.from_pretrained(str(base_dir))
    _nudge_towards_good(model)
    model.save_pretrained(str(adapter_dir))
    return adapter_dir


class TestGenerateVal128GrpoPool(unittest.TestCase):
    def test_generate_synthetic_8draw_pool_and_resume_identical_and_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions = [
                {"id": "q0", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": [3, 4, 5, 6, 7, 8, 9, 10], "gold": "5"},
                {"id": "q1", "prompt": "Question: What is 4 + 3 ? Answer:", "input_ids": [3, 4, 5, 15, 7, 8, 9, 10], "gold": "7"},
                {"id": "q2", "prompt": "Question: What is 5 + 4 ? Answer:", "input_ids": [3, 4, 5, 14, 7, 15, 9, 10], "gold": "9"},
            ]

            class _FakeGen:
                def __init__(self) -> None:
                    self.calls = 0

                def generate_draws(self, row: dict, *, num_draws: int, seed: int) -> list[dict]:
                    self.calls += 1
                    draws = []
                    for d_idx in range(num_draws):
                        is_ok = (d_idx % 2 == 0)
                        ans = row["gold"] if is_ok else "0"
                        draws.append(
                            {
                                "text": f"Reasoning step #### {ans}",
                                "token_ids": [11, 12, 13, 14 if is_ok else 2],
                                "stop_reason": "eos",
                            }
                        )
                    return draws

            out_full = root / "full" / "val128_grpo_pool.json"
            gen1 = _FakeGen()
            res_full = gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=gen1,
                out_path=out_full,
                draws_per_prompt=8,
                seed=42,
                model_id="tiny-qwen",
                model_sha256="abc123",
            )
            self.assertEqual(gen1.calls, 3)
            self.assertEqual(res_full["schema"], gen_pool.VAL128_GRPO_POOL_SCHEMA)
            self.assertEqual(len(res_full["windows"]), 3)
            for item in res_full["windows"]:
                self.assertEqual(len(item["draws"]), 8)
                for d in item["draws"]:
                    self.assertIn("reward_v3", d)
                    self.assertEqual(len(d["completion_mask"]), len(d["generated_token_ids"]))

            # Simulate interrupted run after 1 question, then resume.
            out_resumed = root / "resumed" / "val128_grpo_pool.json"
            progress_path = out_resumed.with_suffix(".progress.jsonl")
            progress_path.parent.mkdir(parents=True, exist_ok=True)

            class _InterruptGen(_FakeGen):
                def generate_draws(self, row: dict, *, num_draws: int, seed: int) -> list[dict]:
                    if self.calls >= 1:
                        raise RuntimeError("simulated mid-run interruption")
                    return super().generate_draws(row, num_draws=num_draws, seed=seed)

            with self.assertRaises(RuntimeError):
                gen_pool.generate_val128_grpo_pool(
                    questions=questions,
                    generator=_InterruptGen(),
                    out_path=out_resumed,
                    draws_per_prompt=8,
                    seed=42,
                    model_id="tiny-qwen",
                    model_sha256="abc123",
                )
            self.assertTrue(progress_path.exists())
            self.assertFalse(out_resumed.exists())

            gen_resume = _FakeGen()
            gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=gen_resume,
                out_path=out_resumed,
                draws_per_prompt=8,
                seed=42,
                model_id="tiny-qwen",
                model_sha256="abc123",
            )
            # Only remaining 2 questions should be generated.
            self.assertEqual(gen_resume.calls, 2)
            # Generated JSON must match bit-for-bit (normalize timestamps only if needed -> timestamps should not cause drift when deterministic or stripped; better yet, verify payload & bytes).
            full_obj = json.loads(out_full.read_text(encoding="utf-8"))
            resumed_obj = json.loads(out_resumed.read_text(encoding="utf-8"))
            self.assertEqual(full_obj["pool_sha256"], resumed_obj["pool_sha256"])
            self.assertEqual(full_obj["windows"], resumed_obj["windows"])
            self.assertEqual(out_full.read_bytes(), out_resumed.read_bytes())

            # Load verified pool cleanly.
            loaded = rol.load_val128_grpo_pool(out_full, expected_sha256=res_full["file_sha256"])
            self.assertEqual(len(loaded["windows"]), 3)

            # Tamper and verify refusal.
            tampered = dict(full_obj)
            tampered_windows = json.loads(json.dumps(full_obj["windows"]))
            tampered_windows[0]["draws"][0]["reward_v3"] = 99
            tampered["windows"] = tampered_windows
            tampered_path = root / "tampered.json"
            tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                rol.load_val128_grpo_pool(tampered_path)


class TestStage1AndGateRouting(unittest.TestCase):
    def test_stage1_headroom_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base_model", seed=1)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            bad_ids = tok.encode("Reasoning step #### 4", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, root / "dense_grpo", prompt_ids, good_ids)

            pool_items = []
            for idx in range(4):
                draws = []
                for d_idx in range(8):
                    ok = (d_idx % 2 == 0)
                    gen_ids = list(good_ids if ok else bad_ids)
                    draws.append(
                        {
                            "group_id": f"v{idx}",
                            "draw_id": f"v{idx}:draw:{d_idx}",
                            "draw_index": d_idx,
                            "generated_token_ids": gen_ids,
                            "completion_mask": [1] * len(gen_ids),
                            "reward_v3": 1 if ok else 0,
                            "capped": False,
                        }
                    )
                pool_items.append(
                    {
                        "id": f"v{idx}",
                        "group_id": f"v{idx}",
                        "prompt": "Question: What is 2 + 3 ? Answer:",
                        "input_ids": list(prompt_ids),
                        "gold": "5",
                        "draws": draws,
                    }
                )
            val_pool_path = root / "val128_grpo_pool.json"
            pool_payload = {
                "schema": gen_pool.VAL128_GRPO_POOL_SCHEMA,
                "recipe": dict(gen_pool.DEFAULT_RECIPE),
                "windows": pool_items,
                "pool_sha256": _canonical_json_sha256(pool_items),
            }
            pool_payload["payload_sha256"] = _canonical_json_sha256(pool_payload)
            val_pool_bytes = json.dumps(pool_payload, sort_keys=True, indent=2).encode("utf-8")
            val_pool_path.write_bytes(val_pool_bytes)

            out_dir = root / "refs"
            summary = rol.evaluate_offgrpo_references(
                base_model_dir=base_dir,
                dense_adapter_dir=dense_dir,
                val128_pool_path=val_pool_path,
                out_dir=out_dir,
                tis_cap=2.0,
                batch_size=2,
            )
            summary_path = out_dir / "offline_grpo_headroom.json"
            self.assertTrue(summary_path.exists())
            verified = rol.verify_headroom_summary(
                summary_path,
                expected_pool_sha256=_sha256_bytes(val_pool_bytes),
            )
            self.assertAlmostEqual(verified["lambda_scaled"], summary["lambda_scaled"], places=12)
            self.assertIn("delta_j_offgrpo", verified)

            # Tampered summary must be refused.
            tampered = dict(verified)
            tampered["delta_j_offgrpo"] = verified["delta_j_offgrpo"] + 0.5
            tampered_path = root / "tampered_summary.json"
            tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                rol.verify_headroom_summary(tampered_path)

    def test_two_sided_gate_receipt_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lam = 6.0e-4

            # Case 1: survivor_count = 3 -> trigger-run-b1-lower (lambda / 3)
            rec_low = rol.build_gate_receipt(
                arm="scout_r1_s42",
                survivor_count=3,
                current_lambda=lam,
                run_id="run-001",
                summary_sha256="sumsha",
            )
            p_low = root / "gate_low.json"
            p_low.write_text(json.dumps(rec_low, indent=2), encoding="utf-8")
            v_low = rol.verify_gate_receipt(p_low, expected_lambda=lam)
            self.assertEqual(v_low["decision"], "trigger-run-b1-lower")
            self.assertAlmostEqual(v_low["next_lambda"], lam / 3.0, places=12)
            self.assertEqual(
                rol.resolve_arm_order("run_b1", gate_receipt=v_low),
                "r1_s42_b1",
            )
            with self.assertRaises(ValueError):
                rol.resolve_arm_order("r1_s43", gate_receipt=v_low)

            # Case 2: survivor_count = 12 -> pass -> r1_s43 authorized & run_b1/run_b2 refused
            rec_pass = rol.build_gate_receipt(
                arm="scout_r1_s42",
                survivor_count=12,
                current_lambda=lam,
                run_id="run-001",
                summary_sha256="sumsha",
            )
            p_pass = root / "gate_pass.json"
            p_pass.write_text(json.dumps(rec_pass, indent=2), encoding="utf-8")
            v_pass = rol.verify_gate_receipt(p_pass, expected_lambda=lam)
            self.assertEqual(v_pass["decision"], "pass")
            self.assertEqual(rol.resolve_arm_order("r1_s43", gate_receipt=v_pass), "r1_s43")
            with self.assertRaises(ValueError):
                rol.resolve_arm_order("run_b1", gate_receipt=v_pass)
            with self.assertRaises(ValueError):
                rol.resolve_arm_order("run_b2", gate_receipt=v_pass)

            # Case 3: survivor_count = 45 -> trigger-run-b2-higher (lambda * 3)
            rec_high = rol.build_gate_receipt(
                arm="scout_r1_s42",
                survivor_count=45,
                current_lambda=lam,
                run_id="run-001",
                summary_sha256="sumsha",
            )
            p_high = root / "gate_high.json"
            p_high.write_text(json.dumps(rec_high, indent=2), encoding="utf-8")
            v_high = rol.verify_gate_receipt(p_high, expected_lambda=lam)
            self.assertEqual(v_high["decision"], "trigger-run-b2-higher")
            self.assertAlmostEqual(v_high["next_lambda"], lam * 3.0, places=12)
            self.assertEqual(rol.resolve_arm_order("run_b2", gate_receipt=v_high), "r1_s42_b2")
            with self.assertRaises(ValueError):
                rol.resolve_arm_order("run_b1", gate_receipt=v_high)

            # Wrong expected lambda or tampered receipt rejected.
            with self.assertRaises(ValueError):
                rol.verify_gate_receipt(p_pass, expected_lambda=lam * 2.0)

            tampered = dict(rec_pass)
            tampered["survivor_count"] = 20
            p_tampered = root / "gate_tampered.json"
            p_tampered.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                rol.verify_gate_receipt(p_tampered)


class TestFullCPUChainExecution(unittest.TestCase):
    def test_full_chain_preflight_qualification_refs_train_eval_and_utime_safe_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_root = root / "local"
            volume_root = root / "volume"
            local_root.mkdir()
            volume_root.mkdir()

            base_dir = _tiny_qwen_model(local_root / "models" / "base", seed=7)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(
                base_dir, local_root / "models" / "dense", prompt_ids, good_ids
            )

            pool_dir, pool_handoff_sha = _build_offline_pool(
                volume_root / "imports" / "offline-grpo-v1",
                tok,
                num_windows=2,
                prompts_per_window=4,
            )

            # Generate synthetic val128_grpo_pool (2 prompts x 4 draws for fast CPU chain test).
            val_pool_path = local_root / "inputs" / "val128_grpo_pool.json"
            questions = [
                {
                    "id": "v0",
                    "prompt": "Question: What is 2 + 3 ? Answer:",
                    "prompt_token_ids": list(prompt_ids),
                    "gold": "5",
                },
                {
                    "id": "v1",
                    "prompt": "Question: What is 4 + 3 ? Answer:",
                    "prompt_token_ids": list(prompt_ids),
                    "gold": "7",
                },
            ]

            class _FastGen:
                def generate_draws(self, row: dict, *, num_draws: int, seed: int) -> list[dict]:
                    out = []
                    for i in range(num_draws):
                        ok = (i % 2 == 0)
                        txt = f"Reasoning step #### {row['gold'] if ok else '4'}"
                        toks = tok.encode(txt, add_special_tokens=False)
                        if not toks:
                            toks = [11, 12, 13, 14 if ok else 15]
                        out.append(
                            {
                                "text": txt,
                                "token_ids": toks,
                                "stop_reason": "eos",
                            }
                        )
                    return out

            gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=_FastGen(),
                out_path=val_pool_path,
                draws_per_prompt=8,
                seed=42,
                model_id=str(base_dir),
                model_sha256="tinybase",
            )

            # Minimal verified bundle manifest under artifact_root.
            artifact_root = local_root / "artifacts"
            artifact_root.mkdir(parents=True, exist_ok=True)
            val_items_rel = "validation/val_items.json"
            (artifact_root / val_items_rel).parent.mkdir(parents=True, exist_ok=True)
            (artifact_root / val_items_rel).write_text(json.dumps(questions), encoding="utf-8")
            tok_rel = "model/tokenizer.json"
            (artifact_root / tok_rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base_dir / "tokenizer.json", artifact_root / tok_rel)
            gen_cfg_rel = "model/generation_config.json"
            if (base_dir / "generation_config.json").exists():
                shutil.copyfile(base_dir / "generation_config.json", artifact_root / gen_cfg_rel)
            else:
                (artifact_root / gen_cfg_rel).write_text(json.dumps({"eos_token_id": int(tok.eos_token_id)}), encoding="utf-8")
            bundle_path = artifact_root / "bundle.json"
            bundle_obj = {
                "schema": "spar.rehearsal_bundle.v1",
                "files": [
                    {
                        "role": "validation:items",
                        "path": val_items_rel,
                        "sha256": _sha256_file(artifact_root / val_items_rel),
                    },
                    {
                        "role": "tokenizer:tokenizer.json",
                        "path": tok_rel,
                        "sha256": _sha256_file(artifact_root / tok_rel),
                    },
                    {
                        "role": "generation-config",
                        "path": gen_cfg_rel,
                        "sha256": _sha256_file(artifact_root / gen_cfg_rel),
                    },
                ],
            }
            bundle_path.write_text(json.dumps(bundle_obj, indent=2), encoding="utf-8")

            draft_path = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-rehearsal-draft.yaml"
            draft = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
            draft["mode"] = "rehearsal"
            draft["arms"] = {
                "scout_r1_s42": {
                    "run_id": "sparse-offgrpo-r1-rehearsal-s42",
                    "rank": 1,
                    "read_lr": 1.5e-3,
                    "seed": 42,
                }
            }
            draft["data"]["total_questions"] = 8
            draft["data"]["steps_per_epoch"] = 2
            draft["data"]["prompts_per_step"] = 4
            draft["data"]["prompts_per_mask"] = 2
            draft["data"]["microbatch_draws"] = 2
            draft["training"]["steps"] = 4
            draft["training"]["warmup_steps"] = 1
            draft["training"]["freeze_after_step"] = 3
            draft["checkpoints"] = [0, 2, 3, 4]
            draft["cadences"]["validation_ce_every"] = 2
            draft["cadences"]["gate_snapshot_every"] = 2
            draft["cadences"]["settle"]["first"] = 2
            draft["cadences"]["settle"]["every"] = 2
            draft["evaluation"]["validation"]["questions"] = 2
            draft["evaluation"]["cohort150"]["steps"] = [4]
            draft["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            draft["evaluation"]["cap"] = 16
            draft["evaluation"]["batch_size"] = 2
            draft["qualification"]["disposable_steps"] = 2
            draft["qualification"]["greedy_questions"] = 1
            draft["qualification"]["cached_vs_forced_rows"] = 2
            draft["inputs"]["offline_pool_dir"] = str(pool_dir)
            draft["inputs"]["offline_grpo_adapter"] = str(dense_dir)

            draft_file = local_root / "launch-draft.yaml"
            draft_file.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")

            record_path = local_root / "launch-record.json"
            ogp.finalize_draft(
                draft_file,
                record_path,
                code_commit="0" * 40,
                executable_sha256=k2p.executable_code_sha256(),
                pod_id="cpu-test-pod",
                fill={
                    "objective.l0_lambda": 1.5e-4,
                    "routing.gate_receipt": "none",
                    "routing.headroom_summary": str(rol.references_dir(volume_root) / "offline_grpo_headroom.json"),
                    "inputs.artifact_root": str(artifact_root),
                    "inputs.bundle": str(bundle_path),
                    "inputs.model_dir": str(base_dir),
                    "inputs.work_dir": str(local_root),
                    "inputs.val128_grpo_pool": str(val_pool_path),
                },
            )
            record = ogp.load_launch_record(
                record_path,
                code_commit="0" * 40,
                executable_sha256=k2p.executable_code_sha256(),
            )
            run_id = rc.chain_run_id(record)

            # Force os.utime to raise PermissionError to verify sl-0 copyfile safety!
            orig_utime = os.utime

            def _refuse_utime(*args, **kwargs):
                raise PermissionError("simulated sl-0 utime refusal")

            def _fake_git_commit() -> str:
                return "0" * 40

            with (
                mock.patch.object(os, "utime", side_effect=_refuse_utime),
                mock.patch.object(rol, "_current_git_commit", side_effect=_fake_git_commit),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_name", return_value="Simulated-CPU-A100"),
                mock.patch.object(torch.cuda, "max_memory_allocated", return_value=1024 * 1024),
                mock.patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
            ):
                chain = rol.build_chain(
                    record,
                    local_root=local_root,
                    volume_root=volume_root,
                    pod_id="cpu-test-pod",
                    volume_identity="sl-0",
                    cpu_test_mode=True,
                    exporter=lambda *args, **kwargs: {"repo": "stub", "verified": True, "revision": "1" * 40},
                )
                cc.precheck(rl.chain_record(record), volume_root, current_pod="cpu-test-pod")
                summary = chain.run()

            self.assertEqual(summary["state"], "complete", msg=summary)
            vol_run_root = cc.run_root(volume_root, run_id)
            self.assertTrue((vol_run_root / rc.QUALIFICATION_DIR / "receipt.json").exists())
            headroom_path = rol.references_dir(vol_run_root) / "offline_grpo_headroom.json"
            self.assertTrue(headroom_path.exists())

            local_arm_dir = local_root / rc.REWIRE_SUBTREE / "arms" / "scout_r1_s42"
            self.assertTrue((local_arm_dir / "gate_receipt.json").exists())
            self.assertTrue((local_arm_dir / "survivors.json").exists())
            self.assertTrue((local_arm_dir / "logs" / "steps.jsonl").exists())

            vol_arm_dir = vol_run_root / rc.REWIRE_SUBTREE / "arms" / "scout_r1_s42"
            ev_dir = vol_arm_dir / rc.ARM_EVIDENCE_DIR
            self.assertTrue((ev_dir / "complete.json").exists())
            self.assertTrue((ev_dir / "gate_receipt.json").exists())
            self.assertTrue((ev_dir / "survivors.json").exists())
            self.assertTrue((ev_dir / "logs" / "steps.jsonl").exists())

            # Clean-directory restore check: copy ONLY arm_evidence to a clean dir and restore.
            restore_target = root / "restored_arm"
            clean_ev = restore_target / rc.ARM_EVIDENCE_DIR
            rol._sealed_copyfile_tree(ev_dir, clean_ev)
            restored = rc.restore_arm_evidence(restore_target)
            self.assertIn("plan.json", restored)
            self.assertIn("gate_receipt.json", restored)
            self.assertIn("survivors.json", restored)
            self.assertTrue((restore_target / "logs" / "steps.jsonl").exists())
            self.assertTrue((restore_target / "training-complete.json").exists())


class TestReviewRegressionFindings(unittest.TestCase):
    def test_finding1a_cohort150_loader_passes_encode(self) -> None:
        from pilot_eval import c_attribution_bundle as cb
        from pilot_eval import rewire_bundle as rb

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base", seed=2)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt = "Question: What is 2 + 3 ? Answer:"
            prompt_ids = tok.encode(prompt, add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, root / "dense", prompt_ids, good_ids)
            (dense_dir / "adapter_model.safetensors").touch(exist_ok=True)
            pool_dir, _ = _build_offline_pool(root / "pool", tok, num_windows=2, prompts_per_window=4)
            val_pool_path = root / "val_pool.json"
            gen_pool.generate_val128_grpo_pool(
                questions=[
                    {"id": "v0", "prompt": prompt, "input_ids": list(prompt_ids), "gold": "5"},
                    {"id": "v1", "prompt": prompt, "input_ids": list(prompt_ids), "gold": "7"},
                ],
                generator=mock.MagicMock(
                    generate_draws=lambda row, num_draws, seed: [
                        {"text": "Reasoning step #### 5", "token_ids": list(good_ids), "stop_reason": "eos"}
                        for _ in range(num_draws)
                    ]
                ),
                out_path=val_pool_path,
                draws_per_prompt=8,
                seed=42,
                model_id=str(base_dir),
                model_sha256="tiny",
            )
            art = root / "art"
            art.mkdir()
            bundle_path = art / "bundle.json"
            bundle_path.write_text(json.dumps({"schema": "prod-stub", "files": []}), encoding="utf-8")

            prod_draft = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-scaled-draft.yaml"
            rec = yaml.safe_load(prod_draft.read_text(encoding="utf-8"))
            rec["code_commit"] = "0" * 40
            rec["executable_sha256"] = k2p.executable_code_sha256()
            rec["pod_id"] = "pod-1"
            rec["objective"]["l0_lambda"] = 6.0e-4
            rec["routing"]["headroom_summary"] = str(root / "refs")
            rec["inputs"]["artifact_root"] = str(art)
            rec["inputs"]["bundle"] = str(bundle_path)
            rec["inputs"]["model_dir"] = str(base_dir)
            rec["inputs"]["work_dir"] = str(root)
            rec["inputs"]["offline_pool_dir"] = str(pool_dir)
            rec["inputs"]["offline_grpo_adapter"] = str(dense_dir)
            rec["inputs"]["val128_grpo_pool"] = str(val_pool_path)
            rec["data"]["total_questions"] = 8
            rec["data"]["steps_per_epoch"] = 2
            rec["data"]["prompts_per_step"] = 4
            rec["evaluation"]["validation"]["questions"] = 2

            fake_val = [
                {"id": "v0", "input_ids": prompt_ids + good_ids, "prompt_tokens": len(prompt_ids), "gold": "5"},
                {"id": "v1", "input_ids": prompt_ids + good_ids, "prompt_tokens": len(prompt_ids), "gold": "7"},
            ]
            fake_c150 = [{"id": "gsm8k:test:0", "prompt": prompt, "gold": "5"}]
            with (
                mock.patch.object(cb, "verify", return_value=None),
                mock.patch.object(ogp, "load_verified_offline_pool", return_value=(json.loads((pool_dir / "windows.json").read_text()), {"handoff_sha256": "a", "windows_sha256": "b", "d_const_tokens": 10.0})),
                mock.patch.object(rol, "file_hash", return_value=ogp.OFFLINE_GRPO_ADAPTER_WEIGHTS_SHA256),
                mock.patch.object(rb, "check_validation", return_value=fake_val),
                mock.patch.object(rb, "check_cohort150", return_value=fake_c150),
            ):
                loaded = rol.load_offgrpo_inputs(rec, cpu_test_mode=True)
            self.assertEqual(loaded["cohort150_question_ids"], ["gsm8k:test:0"])
            self.assertEqual(loaded["cohort150_questions"]["gsm8k:test:0"]["prompt_ids"], prompt_ids)

    def test_finding1b_frozen_base_tensor_hash_matches_trainer(self) -> None:
        from pilot_eval import rewire_module as rm
        from pilot_eval import sft_backend as sb

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = _tiny_qwen_model(Path(tmp) / "base", seed=5)
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            fn = rol.frozen_base_hash_once(None, model_dir=base_dir, verify_bundle=False)
            tensor_sha = fn()
            self.assertEqual(tensor_sha, sb.frozen_weight_hash(model, trained=rm.is_rewire_parameter))
            self.assertNotEqual(tensor_sha, rol.base_hash_once_dir(base_dir))

    def test_finding1c_reference_cohort150_step0_and_step64_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base", seed=6)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            bad_ids = tok.encode("Reasoning step #### 4", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, root / "dense", prompt_ids, good_ids)

            pool_items = []
            for idx in range(2):
                draws = []
                for d_idx in range(8):
                    ok = (d_idx % 2 == 0)
                    g = list(good_ids if ok else bad_ids)
                    draws.append({
                        "group_id": f"v{idx}", "draw_id": f"v{idx}:draw:{d_idx}", "draw_index": d_idx,
                        "generated_token_ids": g, "completion_mask": [1] * len(g),
                        "reward_v3": 1 if ok else 0, "capped": False,
                    })
                pool_items.append({"id": f"v{idx}", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "5", "draws": draws})
            val_pool_path = root / "val.json"
            payload = {"schema": gen_pool.VAL128_GRPO_POOL_SCHEMA, "recipe": dict(gen_pool.DEFAULT_RECIPE, temperature=1.0), "windows": pool_items, "pool_sha256": _canonical_json_sha256(pool_items)}
            payload["payload_sha256"] = _canonical_json_sha256(payload)
            val_pool_path.write_text(json.dumps(payload), encoding="utf-8")

            summary = rol.evaluate_offgrpo_references(
                base_model_dir=base_dir,
                dense_adapter_dir=dense_dir,
                val128_pool_path=val_pool_path,
                out_dir=root / "refs",
                tis_cap=2.0,
                batch_size=2,
                pad_token_id=int(tok.pad_token_id),
                eos_token_id=int(tok.eos_token_id),
                val_questions={"v0": {"prompt_ids": prompt_ids, "gold": "5"}},
                val_question_ids=["v0"],
                cohort150_questions={"c0": {"prompt_ids": prompt_ids, "gold": "5"}},
                cohort150_question_ids=["c0"],
                cap=8,
                mode="production",
                final_step=1024,
            )
            self.assertIn("cohort150_accuracy", summary["greedy"]["untuned"])
            self.assertIn("cohort150_accuracy", summary["greedy"]["dense_grpo"])

    def test_finding2_val128_no_gold_leakage_and_temp_1_enforced(self) -> None:
        self.assertEqual(gen_pool.DEFAULT_RECIPE["temperature"], 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base", seed=9)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            prompt_ids = [3, 4, 5, 6, 7, 8, 9, 10]
            gold_ids = [11, 12, 13, 14]
            supervised_row = {
                "id": "v0",
                "prompt": "Question: What is 2 + 3 ? Answer:",
                "input_ids": prompt_ids + gold_ids,
                "prompt_tokens": len(prompt_ids),
                "labels": [-100] * len(prompt_ids) + gold_ids,
                "gold": "5",
            }
            seen_prompts: list[list[int]] = []

            def _spy_generate(*, input_ids, **kwargs):
                seen_prompts.append(input_ids[0].tolist())
                return torch.cat([input_ids, torch.tensor([[11, 12, 13, 14, int(tok.eos_token_id)]])], dim=1)

            gen = gen_pool.HFUntunedPoolGenerator(model, tok, eos_token_id=int(tok.eos_token_id), cap_tokens=8)
            self.assertEqual(gen.engine.temperature, 1.0)
            with mock.patch.object(model, "generate", side_effect=_spy_generate):
                res = gen_pool.generate_val128_grpo_pool(
                    questions=[supervised_row],
                    generator=gen,
                    out_path=root / "val.json",
                    draws_per_prompt=8,
                    seed=42,
                    model_id=str(base_dir),
                    model_sha256="tiny",
                )
            self.assertEqual(len(seen_prompts), 8)
            for seen in seen_prompts:
                self.assertEqual(seen, prompt_ids)
            self.assertEqual(res["windows"][0]["input_ids"], prompt_ids)

            with self.assertRaises(ValueError):
                gen_pool.extract_prompt_token_ids({"id": "bad", "input_ids": prompt_ids + gold_ids, "labels": [-100] * 12})

            # Reject T=0.6 pool.
            bad_t = json.loads((root / "val.json").read_text())
            bad_t["recipe"]["temperature"] = 0.6
            del bad_t["payload_sha256"]
            bad_t["payload_sha256"] = _canonical_json_sha256(bad_t)
            bad_t_path = root / "bad_temp.json"
            bad_t_path.write_text(json.dumps(bad_t), encoding="utf-8")
            with self.assertRaises(ValueError):
                rol.load_val128_grpo_pool(bad_t_path)

            # Reject gold-contaminated prompt IDs against frozen validation prompt_ids.
            with self.assertRaises(ValueError):
                rol.load_val128_grpo_pool(root / "val.json", expected_prompt_ids={"v0": [3, 4, 5]})

    def test_finding3_production_scout_gate_and_bound_receipt(self) -> None:
        with self.assertRaises(ValueError):
            rol.resolve_arm_order("sparse-offgrpo-r1-scaled-s43")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prod_draft = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-scaled-draft.yaml"
            rec = yaml.safe_load(prod_draft.read_text(encoding="utf-8"))
            rec["code_commit"] = "0" * 40
            rec["executable_sha256"] = k2p.executable_code_sha256()
            rec["pod_id"] = "pod-1"
            rec["objective"]["l0_lambda"] = 6.0e-4
            rec["routing"]["headroom_summary"] = str(root / "refs")
            rec["inputs"]["artifact_root"] = str(root / "art")
            rec["inputs"]["bundle"] = str(root / "bundle.json")
            rec["inputs"]["model_dir"] = str(root / "base")
            rec["inputs"]["work_dir"] = str(root)
            rec["inputs"]["offline_grpo_adapter"] = str(root / "dense")
            rec["inputs"]["val128_grpo_pool"] = str(root / "val.json")

            fake_data = {
                "arm_plans": {
                    "sparse-offgrpo-r1-scaled-s42": {"arm": "sparse-offgrpo-r1-scaled-s42", "plan_sha256": "p42", "seed": 42, "settings": {"objective": {"l0_lambda": 6.0e-4}}, "inputs": {"a": "1"}},
                    "sparse-offgrpo-r1-scaled-s43": {"arm": "sparse-offgrpo-r1-scaled-s43", "plan_sha256": "p43", "seed": 43, "settings": {"objective": {"l0_lambda": 6.0e-4}}, "inputs": {"a": "1"}},
                }
            }
            # Without --only-arm, production schedules s42 only.
            self.assertEqual(
                rol.resolve_production_arms(rec, data=fake_data, only_arm=None),
                ["sparse-offgrpo-r1-scaled-s42"],
            )
            # Without receipt, s43 is refused.
            with self.assertRaises(rol.LaunchRefused):
                rol.resolve_production_arms(rec, data=fake_data, only_arm="sparse-offgrpo-r1-scaled-s43")

            # A spoofed receipt lacking verified completed scout arm bindings is refused.
            spoof = rol.build_gate_receipt(
                arm="sparse-offgrpo-r1-scaled-s42",
                survivor_count=12,
                current_lambda=6.0e-4,
                run_id=rc.chain_run_id(rec),
                summary_sha256="sumsha",
            )
            spoof_path = root / "spoof_receipt.json"
            spoof_path.write_text(json.dumps(spoof), encoding="utf-8")
            with self.assertRaises((ValueError, rol.LaunchRefused)):
                rol.resolve_production_arms(rec, data=fake_data, only_arm="sparse-offgrpo-r1-scaled-s43", gate_receipt=spoof_path)

            # Build a genuine completed tiny s42 arm with [4, 40] binary survivors -> authorizes s43, rejects tamper.
            from pilot_eval import rewire_checkpoint as rckpt
            from pilot_eval import rewire_grpo_training as rgrpo
            from pilot_eval import rewire_module as rm
            from pilot_eval import sparse_rewiring_plan as sp

            base_dir = _tiny_qwen_model(root / "base", seed=13)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            pool_dir, _ = _build_offline_pool(root / "pool", tok, num_windows=2, prompts_per_window=4)
            wins, pmeta = ogp.load_verified_offline_pool(pool_dir, require_full_512=False)
            rec["mode"] = "rehearsal"
            rec["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
            rec["training"].update({"steps": 2, "warmup_steps": 1, "freeze_after_step": 1})
            rec["checkpoints"] = [0, 1, 2]
            rec["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 1, "every": 1, "jaccard_min": 0.99, "expected_change_max": 0.02}})
            rec["evaluation"]["cohort150"]["steps"] = [2]
            rec["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            rec["qualification"].update({"disposable_steps": 1, "greedy_questions": 1, "cached_vs_forced_rows": 1})
            plan42 = rol._adapt_plan_for_local_model(
                ogp.plan_from_pool(rec, "sparse-offgrpo-r1-scaled-s42", wins, pool_meta=pmeta, extra_inputs_sha256={"h": "1"}),
                base_dir,
            )
            plan43 = rol._adapt_plan_for_local_model(
                ogp.plan_from_pool(rec, "sparse-offgrpo-r1-scaled-s43", wins, pool_meta=pmeta, extra_inputs_sha256={"h": "1"}),
                base_dir,
            )
            rec["mode"] = "production"
            s42_dir = root / "s42_arm"
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            # Freeze exactly 10 survivors in layer 0 so count_gates(frozen=True) == 10 (inside [4, 40]).
            for m in rm.modules(model):
                with torch.no_grad():
                    m.rewire_log_alpha.fill_(-20.0)
                    if m.layer == 0:
                        m.rewire_log_alpha[:10].fill_(20.0)
            ref_lp = rgrpo.precompute_base_log_probs(model, wins, pad_token_id=int(tok.pad_token_id), batch_size=4)
            src = rgrpo.OfflinePoolWindowSource(wins, [s["ids"] for s in plan42["steps"]], ref_lp, prompts_per_mask=2)
            base_sha = rol.frozen_base_hash_once(None, model_dir=base_dir, verify_bundle=False)()
            rckpt.run_arm(
                s42_dir,
                plan42,
                model_factory=lambda: model,
                train=lambda m, p, sink: rgrpo.train_rewire_grpo(
                    m, src, s42_dir, plan=p, d_const_tokens=float(pmeta["d_const_tokens"]),
                    sink=sink, pad_token_id=int(tok.pad_token_id), model_context_limit=64,
                    expected_base_sha256=base_sha, execution_kind="cpu-fixture", gradient_checkpointing=False,
                ),
                runtime_sha256="rt0",
                code_commit=rec["code_commit"],
            )
            (s42_dir / "plan.json").write_bytes(json.dumps(plan42).encode("utf-8"))
            from pilot_eval import attribution_units as au
            headroom_doc = {
                "schema": rol.HEADROOM_SCHEMA,
                "val128_pool_file_sha256": "poolfile",
                "val128_pool_sha256": "poolsha",
                "base_model_sha256": "base",
                "dense_adapter_sha256": "dense",
                "tis_cap": 2.0,
                "j_untuned": 0.1,
                "j_dense": 0.1 + ogp.GOLD_VAL_CE_HEADROOM,
                "delta_j_offgrpo": ogp.GOLD_VAL_CE_HEADROOM,
                "gold_headroom": ogp.GOLD_VAL_CE_HEADROOM,
                "headroom_ratio": 1.0,
                "lambda_matched_ref": ogp.GOLD_MATCHED_LAMBDA,
                "lambda_scaled": ogp.GOLD_MATCHED_LAMBDA,
                "untuned_kl_k3": 0.0,
                "dense_kl_k3": 0.01,
                "greedy": {},
            }
            headroom_doc["summary_sha256"] = rol._canonical_sha256(headroom_doc)
            au.seal_run(root / "refs", {"offline_grpo_headroom.json": headroom_doc})
            real_data = {"arm_plans": {"sparse-offgrpo-r1-scaled-s42": plan42, "sparse-offgrpo-r1-scaled-s43": plan43}}
            real_receipt = rol.check_scout_gate(
                s42_dir,
                expected_plan=plan42,
                require_exact_plan_sha=True,
                expected_final_step=2,
                expected_inputs_sha256=plan42["inputs"],
                expected_code_commit=rec["code_commit"],
                expected_executable_sha256=rec["executable_sha256"],
                headroom_summary=root / "refs",
                write_receipt=root / "real_gate.json",
            )
            self.assertEqual(real_receipt["decision"], "pass")
            self.assertGreaterEqual(real_receipt["survivor_count"], 4)
            self.assertLessEqual(real_receipt["survivor_count"], 40)
            self.assertEqual(
                rol.resolve_production_arms(rec, data=real_data, only_arm="sparse-offgrpo-r1-scaled-s43", gate_receipt=root / "real_gate.json"),
                ["sparse-offgrpo-r1-scaled-s43"],
            )
            # Mismatched lambda or tampered survivor_count against completed arm must be refused.
            rec_wrong_lam = json.loads(json.dumps(rec))
            rec_wrong_lam["objective"]["l0_lambda"] = 9.0e-4
            with self.assertRaises((ValueError, rol.LaunchRefused)):
                rol.resolve_production_arms(rec_wrong_lam, data=real_data, only_arm="sparse-offgrpo-r1-scaled-s43", gate_receipt=root / "real_gate.json")
            tampered_r = dict(real_receipt, survivor_count=15)
            del tampered_r["receipt_sha256"]
            tampered_r["receipt_sha256"] = rol._canonical_sha256(tampered_r)
            (root / "tampered_real_gate.json").write_text(json.dumps(tampered_r), encoding="utf-8")
            with self.assertRaises((ValueError, rol.LaunchRefused)):
                rol.resolve_production_arms(rec, data=real_data, only_arm="sparse-offgrpo-r1-scaled-s43", gate_receipt=root / "tampered_real_gate.json")

    def test_finding4_stop_pod_refuses_missing_or_wrong_runpod_pod_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_root = root / "local"
            volume_root = root / "volume"
            local_root.mkdir()
            volume_root.mkdir()
            base_dir = _tiny_qwen_model(local_root / "base", seed=11)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, local_root / "dense", prompt_ids, good_ids)
            pool_dir, _ = _build_offline_pool(volume_root / "pool", tok, num_windows=2, prompts_per_window=4)
            val_pool_path = local_root / "val.json"
            questions = [
                {"id": "v0", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "5"},
                {"id": "v1", "prompt": "Question: What is 4 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "7"},
            ]
            gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=mock.MagicMock(
                    generate_draws=lambda row, num_draws, seed: [
                        {"text": f"Reasoning step #### {row['gold']}", "token_ids": list(good_ids), "stop_reason": "eos"}
                        for _ in range(num_draws)
                    ]
                ),
                out_path=val_pool_path,
                draws_per_prompt=8,
                seed=42,
                model_id=str(base_dir),
                model_sha256="tinybase",
            )
            art = local_root / "art"
            art.mkdir()
            (art / "tok.json").write_text((base_dir / "tokenizer.json").read_text())
            (art / "gen.json").write_text(json.dumps({"eos_token_id": int(tok.eos_token_id)}))
            bundle_path = art / "bundle.json"
            bundle_path.write_text(json.dumps({"schema": "r", "files": [
                {"role": "tokenizer:tokenizer.json", "path": "tok.json", "sha256": _sha256_file(art / "tok.json")},
                {"role": "generation-config", "path": "gen.json", "sha256": _sha256_file(art / "gen.json")},
            ]}))
            draft_path = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-rehearsal-draft.yaml"
            draft = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
            draft["arms"] = {"scout_r1_s42": {"run_id": "sparse-offgrpo-r1-rehearsal-s42", "rank": 1, "read_lr": 1.5e-3, "seed": 42}}
            draft["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
            draft["training"].update({"steps": 4, "warmup_steps": 1, "freeze_after_step": 3})
            draft["checkpoints"] = [0, 2, 3, 4]
            draft["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 2, "every": 2, "jaccard_min": 0.99, "expected_change_max": 0.02}})
            draft["evaluation"]["validation"]["questions"] = 2
            draft["evaluation"]["cohort150"]["steps"] = [4]
            draft["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            draft["evaluation"]["cap"] = 16
            draft["evaluation"]["batch_size"] = 2
            draft["qualification"].update({"disposable_steps": 2, "greedy_questions": 1, "cached_vs_forced_rows": 2})
            draft["inputs"]["offline_pool_dir"] = str(pool_dir)
            draft["inputs"]["offline_grpo_adapter"] = str(dense_dir)
            dfile = local_root / "d.yaml"
            dfile.write_text(yaml.safe_dump(draft, sort_keys=False))
            rpath = local_root / "r.json"
            ogp.finalize_draft(
                dfile, rpath, code_commit="0" * 40, executable_sha256=k2p.executable_code_sha256(),
                pod_id="pod-in-record",
                fill={
                    "objective.l0_lambda": 1.5e-4, "routing.gate_receipt": "none",
                    "routing.headroom_summary": str(rol.references_dir(volume_root) / "offline_grpo_headroom.json"),
                    "inputs.artifact_root": str(art), "inputs.bundle": str(bundle_path),
                    "inputs.model_dir": str(base_dir), "inputs.work_dir": str(local_root),
                    "inputs.val128_grpo_pool": str(val_pool_path),
                },
            )
            record = ogp.load_launch_record(rpath, code_commit="0" * 40, executable_sha256=k2p.executable_code_sha256())
            spy_calls: list[object] = []

            def _spy_runner(*args, **kwargs):
                spy_calls.append((args, kwargs))
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            # Unset RUNPOD_POD_ID and wrong RUNPOD_POD_ID must both refuse without calling stop runner.
            for idx, env_pod in enumerate((None, "wrong-pod")):
                env_patch = {"RUNPOD_POD_ID": env_pod} if env_pod is not None else {}
                clean_env = {k: v for k, v in os.environ.items() if k != "RUNPOD_POD_ID"}
                clean_env.update(env_patch)
                attempt_local = local_root / f"attempt_{idx}"
                attempt_vol = volume_root / f"attempt_{idx}"
                attempt_local.mkdir(parents=True, exist_ok=True)
                attempt_vol.mkdir(parents=True, exist_ok=True)
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(rol, "_current_git_commit", return_value="0" * 40),
                ):
                    chain = rol.build_chain(
                        record, local_root=attempt_local, volume_root=attempt_vol,
                        volume_identity="sl-0", stop_pod=True, cpu_test_mode=True, runner=_spy_runner,
                    )
                    summary = chain.run()
                self.assertEqual(summary["state"], "failed")
                self.assertFalse(chain.pod_confirmed)
                self.assertEqual(spy_calls, [])


class TestRound2ReviewFindings(unittest.TestCase):
    def test_round2_finding1_seal_refuses_mismatched_pool_and_train_checks_headroom_lambda(self) -> None:
        from pilot_eval import attribution_units as au

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base", seed=21)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, root / "dense", prompt_ids, good_ids)
            val_pool_path = root / "val_pool.json"
            gen_pool.generate_val128_grpo_pool(
                questions=[
                    {"id": "v0", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "5"},
                    {"id": "v1", "prompt": "Question: What is 4 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "7"},
                ],
                generator=mock.MagicMock(
                    generate_draws=lambda row, num_draws, seed: [
                        {"text": f"Reasoning step #### {row['gold']}", "token_ids": list(good_ids), "stop_reason": "eos"}
                        for _ in range(num_draws)
                    ]
                ),
                out_path=val_pool_path,
                draws_per_prompt=8,
                seed=42,
                model_id=str(base_dir),
                model_sha256="tiny",
            )
            headroom_doc = {
                "schema": rol.HEADROOM_SCHEMA,
                "val128_pool_file_sha256": "0" * 64,  # intentionally from a DIFFERENT pool file
                "val128_pool_sha256": "poolsha",
                "base_model_sha256": "base",
                "dense_adapter_sha256": "dense",
                "tis_cap": 2.0,
                "j_untuned": 0.1,
                "j_dense": 0.1 + ogp.GOLD_VAL_CE_HEADROOM,
                "delta_j_offgrpo": ogp.GOLD_VAL_CE_HEADROOM,
                "gold_headroom": ogp.GOLD_VAL_CE_HEADROOM,
                "headroom_ratio": 1.0,
                "lambda_matched_ref": ogp.GOLD_MATCHED_LAMBDA,
                "lambda_scaled": ogp.GOLD_MATCHED_LAMBDA,
                "untuned_kl_k3": 0.0,
                "dense_kl_k3": 0.01,
                "greedy": {},
            }
            headroom_doc["summary_sha256"] = rol._canonical_sha256(headroom_doc)
            au.seal_run(root / "refs", {"offline_grpo_headroom.json": headroom_doc})

            draft_path = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-scaled-draft.yaml"
            with self.assertRaises(ValueError):
                rol.seal_offgrpo_draft(
                    draft_path,
                    root / "out.json",
                    artifact_root=str(root / "art"),
                    bundle=str(root / "bundle.json"),
                    model_dir=str(base_dir),
                    work_dir=str(root),
                    val128_grpo_pool=str(val_pool_path),
                    headroom_summary=str(root / "refs"),
                    pod_id="pod-1",
                    code_identity={"code_commit": "0" * 40, "executable_sha256": "e" * 64},
                )

            # Also verify train-time headroom lambda check refuses stale/mismatched sealed lambda in production.
            headroom_ok = dict(headroom_doc)
            headroom_ok["val128_pool_file_sha256"] = rol.file_hash(val_pool_path)
            with self.assertRaises(rol.LaunchRefused):
                rol._verify_train_headroom_binding(
                    mode="production",
                    lambda_regime="scaled",
                    plan_lambda=1.5e-4,
                    factor=3.0,
                    headroom=headroom_ok,
                    expected_pool_file_sha256=headroom_ok["val128_pool_file_sha256"],
                )

    def test_round2_finding2_receipt_thresholds_factor_and_run_b_scout_identity(self) -> None:
        from pilot_eval import attribution_units as au
        from pilot_eval import rewire_checkpoint as rckpt
        from pilot_eval import rewire_grpo_training as rgrpo
        from pilot_eval import rewire_module as rm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prod_draft = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-scaled-draft.yaml"
            rec = yaml.safe_load(prod_draft.read_text(encoding="utf-8"))
            rec["code_commit"] = "0" * 40
            rec["executable_sha256"] = k2p.executable_code_sha256()
            rec["pod_id"] = "pod-1"
            rec["objective"]["l0_lambda"] = ogp.GOLD_MATCHED_LAMBDA
            rec["routing"]["headroom_summary"] = str(root / "refs")
            rec["inputs"]["artifact_root"] = str(root / "art")
            rec["inputs"]["bundle"] = str(root / "bundle.json")
            rec["inputs"]["model_dir"] = str(root / "base")
            rec["inputs"]["work_dir"] = str(root)
            rec["inputs"]["offline_grpo_adapter"] = str(root / "dense")
            rec["inputs"]["val128_grpo_pool"] = str(root / "val.json")

            base_dir = _tiny_qwen_model(root / "base", seed=22)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            pool_dir, _ = _build_offline_pool(root / "pool", tok, num_windows=2, prompts_per_window=4)
            wins, pmeta = ogp.load_verified_offline_pool(pool_dir, require_full_512=False)

            rec["mode"] = "rehearsal"
            rec["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
            rec["training"].update({"steps": 2, "warmup_steps": 1, "freeze_after_step": 1})
            rec["checkpoints"] = [0, 1, 2]
            rec["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 1, "every": 1, "jaccard_min": 0.99, "expected_change_max": 0.02}})
            rec["evaluation"]["cohort150"]["steps"] = [2]
            rec["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            rec["qualification"].update({"disposable_steps": 1, "greedy_questions": 1, "cached_vs_forced_rows": 1})

            plan42 = rol._adapt_plan_for_local_model(
                ogp.plan_from_pool(rec, "sparse-offgrpo-r1-scaled-s42", wins, pool_meta=pmeta, extra_inputs_sha256={"h": "1"}),
                base_dir,
            )
            plan43 = rol._adapt_plan_for_local_model(
                ogp.plan_from_pool(rec, "sparse-offgrpo-r1-scaled-s43", wins, pool_meta=pmeta, extra_inputs_sha256={"h": "1"}),
                base_dir,
            )
            rec["mode"] = "production"

            # Genuine completed s42 checkpoint with ONLY 2 binary survivors (< record survivor_min=4).
            s42_dir = root / "s42_two_surv"
            model = AutoModelForCausalLM.from_pretrained(str(base_dir))
            rm.install(model, rank=1, seed=42, mask_init=1.0)
            for m in rm.modules(model):
                with torch.no_grad():
                    m.rewire_log_alpha.fill_(-20.0)
                    if m.layer == 0:
                        m.rewire_log_alpha[:2].fill_(20.0)
            ref_lp = rgrpo.precompute_base_log_probs(model, wins, pad_token_id=int(tok.pad_token_id), batch_size=4)
            src = rgrpo.OfflinePoolWindowSource(wins, [s["ids"] for s in plan42["steps"]], ref_lp, prompts_per_mask=2)
            base_sha = rol.frozen_base_hash_once(None, model_dir=base_dir, verify_bundle=False)()
            rckpt.run_arm(
                s42_dir,
                plan42,
                model_factory=lambda: model,
                train=lambda m, p, sink: rgrpo.train_rewire_grpo(
                    m, src, s42_dir, plan=p, d_const_tokens=float(pmeta["d_const_tokens"]),
                    sink=sink, pad_token_id=int(tok.pad_token_id), model_context_limit=64,
                    expected_base_sha256=base_sha, execution_kind="cpu-fixture", gradient_checkpointing=False,
                ),
                runtime_sha256="rt0",
                code_commit=rec["code_commit"],
            )
            (s42_dir / "plan.json").write_bytes(json.dumps(plan42).encode("utf-8"))

            headroom_doc = {
                "schema": rol.HEADROOM_SCHEMA,
                "val128_pool_file_sha256": "poolfile",
                "val128_pool_sha256": "poolsha",
                "base_model_sha256": "base",
                "dense_adapter_sha256": "dense",
                "tis_cap": 2.0,
                "j_untuned": 0.1,
                "j_dense": 0.1 + ogp.GOLD_VAL_CE_HEADROOM,
                "delta_j_offgrpo": ogp.GOLD_VAL_CE_HEADROOM,
                "gold_headroom": ogp.GOLD_VAL_CE_HEADROOM,
                "headroom_ratio": 1.0,
                "lambda_matched_ref": ogp.GOLD_MATCHED_LAMBDA,
                "lambda_scaled": ogp.GOLD_MATCHED_LAMBDA,
                "untuned_kl_k3": 0.0,
                "dense_kl_k3": 0.01,
                "greedy": {},
            }
            headroom_doc["summary_sha256"] = rol._canonical_sha256(headroom_doc)
            au.seal_run(root / "refs", {"offline_grpo_headroom.json": headroom_doc})

            # Craft self-consistent receipt with survivor_min=1 (claim 2 survivors == 'pass').
            loose_receipt = rol.check_scout_gate(
                s42_dir,
                expected_plan=plan42,
                require_exact_plan_sha=True,
                expected_final_step=2,
                expected_inputs_sha256=plan42["inputs"],
                expected_code_commit=rec["code_commit"],
                expected_executable_sha256=rec["executable_sha256"],
                min_survivors=1,
                max_survivors=40,
                factor=3.0,
                headroom_summary=root / "refs",
                write_receipt=root / "loose_gate.json",
            )
            self.assertEqual(loose_receipt["decision"], "pass")
            self.assertEqual(loose_receipt["survivor_count"], 2)

            real_data = {
                "arm_plans": {"sparse-offgrpo-r1-scaled-s42": plan42, "sparse-offgrpo-r1-scaled-s43": plan43},
                "val_pool": {"file_sha256": "poolfile"},
            }
            # Direct verify_gate_receipt AND resolve_production_arms must refuse survivor_min=1 against record's min=4.
            with self.assertRaises((ValueError, rol.LaunchRefused)):
                rol.verify_gate_receipt(
                    root / "loose_gate.json",
                    expected_min_survivors=4,
                    expected_max_survivors=40,
                    expected_factor=3.0,
                )
            with self.assertRaises((ValueError, rol.LaunchRefused)):
                rol.resolve_production_arms(
                    rec,
                    data=real_data,
                    only_arm="sparse-offgrpo-r1-scaled-s43",
                    gate_receipt=root / "loose_gate.json",
                )

            # Valid receipt built at record's [4, 40] correctly says trigger-run-b1-lower; Run B must refuse wrong seed (seed=43).
            rec_b1 = json.loads(json.dumps(rec))
            rec_b1["objective"]["lambda_regime"] = "run-b1-lower"
            rec_b1["objective"]["l0_lambda"] = ogp.GOLD_MATCHED_LAMBDA / 3.0
            rec_b1["routing"]["gate_receipt"] = str(root / "wrong_seed_b1.json")
            wrong_seed_receipt = rol.build_gate_receipt(
                arm="sparse-offgrpo-r1-scaled-s43",
                seed=43,
                survivor_count=2,
                current_lambda=ogp.GOLD_MATCHED_LAMBDA,
                run_id="run-0",
                summary_sha256=headroom_doc["summary_sha256"],
                arm_dir=s42_dir,
                arm_plan_sha256=plan42["plan_sha256"],
                training_complete_sha256="tc",
                final_state_sha256="fs",
            )
            (root / "wrong_seed_b1.json").write_text(json.dumps(wrong_seed_receipt), encoding="utf-8")
            with self.assertRaises((ValueError, rol.LaunchRefused)):
                rol.resolve_production_arms(rec_b1, data=real_data, only_arm=None)

    def test_round2_finding3_preflight_identity_and_resume_refuses_changed_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_root = root / "local"
            volume_root = root / "volume"
            local_root.mkdir()
            volume_root.mkdir()

            base_dir = _tiny_qwen_model(local_root / "base", seed=23)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, local_root / "dense", prompt_ids, good_ids)
            pool_dir, _ = _build_offline_pool(volume_root / "pool", tok, num_windows=2, prompts_per_window=4)
            val_pool_path = local_root / "val.json"
            questions = [
                {"id": "v0", "prompt": "Question: What is 2 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "5"},
                {"id": "v1", "prompt": "Question: What is 4 + 3 ? Answer:", "input_ids": list(prompt_ids), "gold": "7"},
            ]
            gen_pool.generate_val128_grpo_pool(
                questions=questions,
                generator=mock.MagicMock(
                    generate_draws=lambda row, num_draws, seed: [
                        {"text": f"Reasoning step #### {row['gold']}", "token_ids": list(good_ids), "stop_reason": "eos"}
                        for _ in range(num_draws)
                    ]
                ),
                out_path=val_pool_path,
                draws_per_prompt=8,
                seed=42,
                model_id=str(base_dir),
                model_sha256="tinybase",
            )
            art = local_root / "art"
            art.mkdir()
            (art / "tok.json").write_text((base_dir / "tokenizer.json").read_text())
            (art / "gen.json").write_text(json.dumps({"eos_token_id": int(tok.eos_token_id)}))
            bundle_path = art / "bundle.json"
            bundle_path.write_text(json.dumps({"schema": "r", "files": [
                {"role": "tokenizer:tokenizer.json", "path": "tok.json", "sha256": _sha256_file(art / "tok.json")},
                {"role": "generation-config", "path": "gen.json", "sha256": _sha256_file(art / "gen.json")},
            ]}))
            draft_path = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-rehearsal-draft.yaml"
            draft = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
            draft["arms"] = {"scout_r1_s42": {"run_id": "sparse-offgrpo-r1-rehearsal-s42", "rank": 1, "read_lr": 1.5e-3, "seed": 42}}
            draft["data"].update({"total_questions": 8, "steps_per_epoch": 2, "prompts_per_step": 4, "prompts_per_mask": 2, "microbatch_draws": 2})
            draft["training"].update({"steps": 4, "warmup_steps": 1, "freeze_after_step": 3})
            draft["checkpoints"] = [0, 2, 3, 4]
            draft["cadences"].update({"validation_ce_every": 2, "gate_snapshot_every": 2, "settle": {"first": 2, "every": 2, "jaccard_min": 0.99, "expected_change_max": 0.02}})
            draft["evaluation"]["validation"]["questions"] = 2
            draft["evaluation"]["cohort150"]["steps"] = [4]
            draft["evaluation"]["eos_token_id"] = int(tok.eos_token_id)
            draft["evaluation"]["cap"] = 16
            draft["evaluation"]["batch_size"] = 2
            draft["qualification"].update({"disposable_steps": 2, "greedy_questions": 1, "cached_vs_forced_rows": 2})
            draft["inputs"]["offline_pool_dir"] = str(pool_dir)
            draft["inputs"]["offline_grpo_adapter"] = str(dense_dir)
            dfile = local_root / "d.yaml"
            dfile.write_text(yaml.safe_dump(draft, sort_keys=False))
            rpath = local_root / "r.json"
            ogp.finalize_draft(
                dfile, rpath, code_commit="0" * 40, executable_sha256=k2p.executable_code_sha256(),
                pod_id="cpu-test-pod",
                fill={
                    "objective.l0_lambda": 1.5e-4, "routing.gate_receipt": "none",
                    "routing.headroom_summary": str(rol.references_dir(volume_root) / "offline_grpo_headroom.json"),
                    "inputs.artifact_root": str(art), "inputs.bundle": str(bundle_path),
                    "inputs.model_dir": str(base_dir), "inputs.work_dir": str(local_root),
                    "inputs.val128_grpo_pool": str(val_pool_path),
                },
            )
            record = ogp.load_launch_record(rpath, code_commit="0" * 40, executable_sha256=k2p.executable_code_sha256())
            run_id = rc.chain_run_id(record)

            # Attempt 1: fail intentionally during references so preflight + qualification finish and save qualified_identity.
            with (
                mock.patch.object(rol, "_current_git_commit", return_value="0" * 40),
                mock.patch.object(rol, "evaluate_offgrpo_references", side_effect=RuntimeError("stop-after-qual")),
            ):
                chain1 = rol.build_chain(
                    record, local_root=local_root, volume_root=volume_root,
                    pod_id="cpu-test-pod", volume_identity="sl-0", cpu_test_mode=True,
                    exporter=lambda *args, **kwargs: {"repo": "stub", "verified": True, "revision": "1" * 40},
                )
                sum1 = chain1.run()
            self.assertEqual(sum1["state"], "failed")
            state_path = cc.run_root(volume_root, run_id) / cc.STATE_FILE
            saved_state = json.loads(state_path.read_text(encoding="utf-8"))
            q_ident = saved_state.get("qualified_identity")
            self.assertIsInstance(q_ident, dict)
            for key in ("runtime", "base_model_sha256", "pool_handoff_sha256", "val128_pool_file_sha256", "dense_adapter_sha256"):
                self.assertIn(key, q_ident)

            # Attempt 2 on fresh local_root with altered runtime version MUST refuse to reuse qualification!
            local_root2 = root / "local2"
            local_root2.mkdir()
            orig_runtime = rol._CPUTestBackend.runtime
            with (
                mock.patch.object(rol, "_current_git_commit", return_value="0" * 40),
                mock.patch.object(rol._CPUTestBackend, "runtime", lambda self: {**orig_runtime(self), "torch": "9.9.9-changed"}),
            ):
                chain2 = rol.build_chain(
                    record, local_root=local_root2, volume_root=volume_root,
                    pod_id="cpu-test-pod", volume_identity="sl-0", cpu_test_mode=True,
                    exporter=lambda *args, **kwargs: {"repo": "stub", "verified": True, "revision": "1" * 40},
                )
                sum2 = chain2.run()
            self.assertEqual(sum2["state"], "stopped")
            self.assertIn("qualified", sum2["stop_reason"])

    def test_cli_references_subcommand_seals_headroom_for_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base", seed=17)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            bad_ids = tok.encode("Wrong #### 99", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, root / "dense", prompt_ids, good_ids)
            val_pool_path = root / "val128_grpo_pool.json"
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
            out_dir = root / "refs"
            rc_code = rol.main([
                "references",
                "--model-dir", str(base_dir),
                "--dense-adapter", str(dense_dir),
                "--val128-grpo-pool", str(val_pool_path),
                "--out-dir", str(out_dir),
                "--batch-size", "2",
                "--eos-token-id", str(tok.eos_token_id),
                "--device", "cpu",
            ])
            self.assertEqual(rc_code, 0)
            pool_loaded = rol.load_val128_grpo_pool(val_pool_path, require_qualified_recipe=True)
            verified = rol.verify_headroom_summary(out_dir, expected_pool_sha256=pool_loaded["file_sha256"])
            self.assertGreater(verified["delta_j_offgrpo"], 0.0)
            self.assertGreater(verified["lambda_scaled"], 0.0)

    def test_launch_shell_script_syntax_and_pod_guard(self) -> None:
        import subprocess
        import sys
        script = rol.REPO / "scripts" / "rewire_offgrpo_launch.sh"
        self.assertTrue(script.is_file())
        chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = root / "rec.json"
            rec.write_text(json.dumps({"pod_id": "pod-other"}), encoding="utf-8")
            env = {**os.environ, "RUNPOD_POD_ID": "pod-here", "PY": sys.executable}
            res = subprocess.run(
                ["bash", str(script), str(rec), str(root / "local"), str(root / "vol"), "--stop-pod"],
                capture_output=True, text=True, env=env,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("pod_id does not match", res.stderr)

    def test_evaluate_offgrpo_references_child_process_signature(self) -> None:
        import inspect
        from pilot_eval import rewire_evaluation as reval

        with mock.patch.object(reval, "run_in_child_process", return_value={"ok": True}) as patched:
            res = rol.evaluate_offgrpo_references(
                base_model_dir="/tmp/base",
                dense_adapter_dir="/tmp/dense",
                val128_pool_path="/tmp/pool.json",
                out_dir="/tmp/out",
                use_child_process=True,
            )
        self.assertEqual(res, {"ok": True})
        patched.assert_called_once()
        args, kwargs = patched.call_args
        inspect.signature(reval.run_in_child_process).bind(*args, **kwargs)
        self.assertEqual(args[0], "pilot_eval.rewire_offgrpo_launch")
        self.assertEqual(args[1], "_offgrpo_reference_child_worker")

    def test_seal_rehearsal_draft_fills_scaled_lambda_from_headroom(self) -> None:
        from pilot_eval import attribution_units as au

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = _tiny_qwen_model(root / "base", seed=29)
            tok = AutoTokenizer.from_pretrained(str(base_dir))
            prompt_ids = tok.encode("Question: What is 2 + 3 ? Answer:", add_special_tokens=False)
            good_ids = tok.encode("Reasoning step #### 5", add_special_tokens=False)
            bad_ids = tok.encode("Wrong #### 99", add_special_tokens=False)
            dense_dir = _create_dense_grpo_adapter_or_dir(base_dir, root / "dense", prompt_ids, good_ids)
            artifact_root = root / "artifacts"
            artifact_root.mkdir()
            (artifact_root / "tok.json").write_text((base_dir / "tokenizer.json").read_text(), encoding="utf-8")
            bundle_path = artifact_root / "bundle.json"
            bundle_path.write_text(json.dumps({"schema": "r", "files": [
                {"role": "tokenizer:tokenizer.json", "path": "tok.json", "sha256": _sha256_file(artifact_root / "tok.json")},
            ]}), encoding="utf-8")
            val_pool_path = root / "val128_grpo_pool.json"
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
            pool_loaded = rol.load_val128_grpo_pool(val_pool_path, require_qualified_recipe=True)
            headroom_dir = root / "refs"
            headroom = {
                "schema": rol.HEADROOM_SCHEMA,
                "val128_pool_file_sha256": pool_loaded["file_sha256"],
                "val128_pool_sha256": pool_loaded["pool_sha256"],
                "base_model_sha256": rol.base_hash_once_dir(base_dir),
                "dense_adapter_sha256": rol.base_hash_once_dir(dense_dir),
                "tis_cap": 2.0,
                "j_untuned": -0.02924658699132428,
                "j_dense": -0.026959820425967056,
                "delta_j_offgrpo": 0.0022867665653572254,
                "gold_headroom": 0.1777,
                "headroom_ratio": 0.0022867665653572254 / 0.1777,
                "lambda_matched_ref": 6.0e-4,
                "lambda_scaled": 7.721215189726142e-6,
            }
            headroom["summary_sha256"] = rol._canonical_sha256(headroom)
            au.seal_run(headroom_dir, {"offline_grpo_headroom.json": headroom})

            draft_path = Path(__file__).resolve().parents[1] / ".scratch" / "sparse-rewiring-offline-grpo" / "launch-record-offgrpo-rehearsal-draft.yaml"
            out_path = root / "sealed-rehearsal.json"
            sealed_path = rol.seal_offgrpo_draft(
                draft_path=draft_path,
                out_path=out_path,
                artifact_root=str(artifact_root),
                bundle=str(bundle_path),
                model_dir=str(base_dir),
                work_dir=str(root / "work"),
                val128_grpo_pool=str(val_pool_path),
                headroom_summary=str(headroom_dir / "offline_grpo_headroom.json"),
                pod_id="pod-test",
                code_identity={"code_commit": "0" * 40, "executable_sha256": k2p.executable_code_sha256()},
            )
            loaded = json.loads(sealed_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(loaded["objective"]["l0_lambda"], 7.721215189726142e-6, places=12)


if __name__ == "__main__":
    unittest.main()
