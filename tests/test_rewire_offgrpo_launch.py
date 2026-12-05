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


if __name__ == "__main__":
    unittest.main()
