"""Strict CPU unit tests for scripts/run_phase_b_causal_suite.py.

Verifies every mathematical invariant on tiny synthetic Qwen2 models BEFORE touching any GPU:
  1. Sparse z_j -> 0 ablation recovers exact untuned base logits & CE when all survivors ablated.
  2. Pure-PyTorch dense_lora_overlay matches merged W + (alpha/r)*B@A to < 1e-5, coexists safely
     with installed RewireMLP, and never mutates base weights.
  3. Dense MLP-read knockout (B_gate[j]=0, B_up[j]=0) recovers exact base logits in BOTH forward()
     and autoregressive generate(use_cache=True).
  4. B1 per-token Δa_j(t), 4-category breakdown, and temporal correlation matrix exactness.
  5. B3 energy- & layer-matched knockout builder disjointness and ranking exactness.
  6. B4 Δh_final effective rank (PR ≈ 1.0, d90 = 1, sparse R^2 ≈ 1.0 on rank-1 final-layer write).
  7. Style flags (LaTeX, Bold, <<>>, ####, Given, repetition loop) & token classifier.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import rewire_module as rm  # noqa: E402
from scripts import run_phase_b_causal_suite as pb  # noqa: E402


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self) -> None:
        self._vocab = {
            0: "<pad>", 1: "Given", 2: "<|im_end|>", 3: " ", 4: "2", 5: "+", 6: "3",
            7: "=", 8: "5", 9: "\n", 10: "**", 11: "####", 12: "Therefore", 13: "\\[",
        }

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self._vocab.get(int(i), f"w{int(i)}") for i in ids if not (skip_special_tokens and int(i) in (0, 2)))


def _make_tiny_qwen(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
    )
    model = Qwen2ForCausalLM(cfg).float().eval()
    return model


def _write_synthetic_lora(
    ad_dir: Path,
    model: Qwen2ForCausalLM,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    projs: tuple[str, ...] = ("gate_proj", "up_proj"),
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ad_dir.mkdir(parents=True, exist_ok=True)
    (ad_dir / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {}
    layers = rm._decoder_layers(model)
    for L, layer in enumerate(layers):
        for proj in projs:
            group = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            lin = getattr(getattr(layer, group), proj)
            out_f, in_f = lin.weight.shape
            A = torch.randn((rank, in_f), generator=g) * 0.1
            B = torch.randn((out_f, rank), generator=g) * 0.1
            tensors[f"base_model.model.model.layers.{L}.{group}.{proj}.lora_A.weight"] = A
            tensors[f"base_model.model.model.layers.{L}.{group}.{proj}.lora_B.weight"] = B
    save_file(tensors, str(ad_dir / "adapter_model.safetensors"))
    return tensors


class PhaseBCausalSuiteTests(unittest.TestCase):
    def test_sparse_ablation_reverts_exact_base_logits_and_ce(self) -> None:
        model = _make_tiny_qwen(seed=1)
        mods = rm.install(model, rank=1, seed=7)
        # Activate exactly 2 survivors: (0, 3) and (1, 10)
        with torch.no_grad():
            for m in mods:
                m.rewire_log_alpha.fill_(-20.0)
                m.rewire_B_gate.zero_()
                m.rewire_B_up.zero_()
            mods[0].rewire_log_alpha[3] = 20.0
            mods[0].rewire_B_gate[3, 0] = 0.8
            mods[0].rewire_B_up[3, 0] = -0.5
            mods[1].rewire_log_alpha[10] = 20.0
            mods[1].rewire_B_gate[10, 0] = -0.6
            mods[1].rewire_B_up[10, 0] = 0.7

        items = [
            {"id": "q0", "prompt_ids": [1, 3, 4], "prompt_tokens": 3, "input_ids": [1, 3, 4, 5, 6, 7, 8, 2],
             "labels": [-100, -100, -100, 5, 6, 7, 8, 2], "gold": "5"},
        ]
        x = torch.tensor([items[0]["input_ids"]], dtype=torch.long)

        with torch.no_grad():
            logits_intact = model(input_ids=x, use_cache=False).logits
            with rm.off(model):
                logits_base = model(input_ids=x, use_cache=False).logits
            base_ce = pb.eval_val_ce(model, items) if False else None
            with rm.off(model):
                base_ce = pb.eval_val_ce(model, items)["val_ce"]
            intact_ce = pb.eval_val_ce(model, items)["val_ce"]

            self.assertGreater((logits_intact - logits_base).abs().max().item(), 1e-4)

            # Ablating ALL 2 survivors recovers exact untuned base logits & CE
            with pb.ablate_sparse_neurons(model, [(0, 3), (1, 10)]):
                logits_all_ab = model(input_ids=x, use_cache=False).logits
                ab_ce = pb.eval_val_ce(model, items)["val_ce"]
            self.assertLess((logits_all_ab - logits_base).abs().max().item(), 1e-6)
            self.assertAlmostEqual(ab_ce, base_ce, places=6)

            # Single-neuron ablation differs from both base and intact, and restores cleanly on exit
            with pb.ablate_sparse_neurons(model, [(0, 3)]):
                logits_one_ab = model(input_ids=x, use_cache=False).logits
            self.assertGreater((logits_one_ab - logits_intact).abs().max().item(), 1e-5)
            self.assertGreater((logits_one_ab - logits_base).abs().max().item(), 1e-5)

            logits_after = model(input_ids=x, use_cache=False).logits
            self.assertLess((logits_after - logits_intact).abs().max().item(), 1e-6)
            self.assertNotAlmostEqual(intact_ce, base_ce, places=5)

    def test_dense_lora_overlay_matches_merged_and_base_clamping_recovers_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ad_dir = Path(tmp) / "lora"
            model = _make_tiny_qwen(seed=2)
            # Install RewireMLP WITH active nonzero weights to verify safe coexistence!
            mods = rm.install(model, rank=1, seed=9)
            with torch.no_grad():
                mods[0].rewire_log_alpha[5] = 20.0
                mods[0].rewire_B_gate[5, 0] = 1.2

            tensors = _write_synthetic_lora(ad_dir, model, rank=4, alpha=8.0, projs=("gate_proj", "up_proj", "q_proj"))
            x = torch.tensor([[1, 3, 4, 5, 6, 7]], dtype=torch.long)

            # Snapshot base weight hash before overlay
            base_w_before = mods[0].gate_proj.weight.detach().clone()

            # Compute exact merged reference on a fresh clone
            ref = _make_tiny_qwen(seed=2)
            with torch.no_grad():
                for L in range(2):
                    for proj in ("gate_proj", "up_proj", "q_proj"):
                        group = "self_attn" if proj == "q_proj" else "mlp"
                        A = tensors[f"base_model.model.model.layers.{L}.{group}.{proj}.lora_A.weight"]
                        B = tensors[f"base_model.model.model.layers.{L}.{group}.{proj}.lora_B.weight"]
                        lin = getattr(getattr(ref.model.layers[L], group), proj)
                        lin.weight.add_((B @ A) * 2.0)
                ref_logits = ref(input_ids=x, use_cache=False).logits

            with torch.no_grad():
                with pb.dense_lora_overlay(model, ad_dir):
                    ov_logits = model(input_ids=x, use_cache=False).logits

            # Exact match to merged LoRA despite RewireMLP being installed on model!
            self.assertLess((ov_logits - ref_logits).abs().max().item(), 1e-5)
            # Base weights untouched
            self.assertTrue(torch.equal(mods[0].gate_proj.weight, base_w_before))
            # RewireMLP restored ON after context exit
            self.assertTrue(all(m.enabled for m in mods))

            # Now test MLP-read-only LoRA: knocking out all 64 neurons recovers EXACT base in forward & generate!
            ad_mlp = Path(tmp) / "lora_mlp"
            _write_synthetic_lora(ad_mlp, model, rank=4, alpha=8.0, projs=("gate_proj", "up_proj"), seed=55)
            all_ko = {0: list(range(64)), 1: list(range(64))}
            with torch.no_grad():
                with rm.off(model):
                    base_logits = model(input_ids=x, use_cache=False).logits
                    base_gen = model.generate(input_ids=x, max_new_tokens=6, do_sample=False, use_cache=True)
                with pb.dense_lora_overlay(model, ad_mlp, knockout_mlp_reads=all_ko):
                    ko_logits = model(input_ids=x, use_cache=False).logits
                    ko_gen = model.generate(input_ids=x, max_new_tokens=6, do_sample=False, use_cache=True)
                with pb.dense_lora_overlay(model, ad_mlp):
                    intact_mlp_logits = model(input_ids=x, use_cache=False).logits

            self.assertGreater((intact_mlp_logits - base_logits).abs().max().item(), 1e-4)
            self.assertLess((ko_logits - base_logits).abs().max().item(), 1e-6)
            self.assertTrue(torch.equal(ko_gen, base_gen))

    def test_b1_per_token_shifts_categories_and_temporal_corr(self) -> None:
        model = _make_tiny_qwen(seed=3)
        mods = rm.install(model, rank=1, seed=11)
        with torch.no_grad():
            for m in mods:
                m.rewire_log_alpha.fill_(-20.0)
            mods[0].rewire_log_alpha[2] = 20.0
            mods[0].rewire_B_gate[2, 0] = 0.7
            mods[0].rewire_B_up[2, 0] = 0.4
            mods[1].rewire_log_alpha[9] = 20.0
            mods[1].rewire_B_gate[9, 0] = -0.5
            mods[1].rewire_B_up[9, 0] = 0.8

        tok = _TinyTokenizer()
        survivors = [
            {"layer": 0, "idx": 2, "label": "L0 #2", "v_norm": 1.0},
            {"layer": 1, "idx": 9, "label": "L1 #9", "v_norm": 1.0},
        ]
        items = [
            {"id": "q0", "prompt_ids": [1, 3], "prompt_tokens": 2,
             "input_ids": [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2],
             "labels": [-100, -100, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2], "gold": "5"},
        ]
        rows, flat = pb.collect_per_token_shifts(model, survivors, items, tok, return_flat_matrix=True)
        self.assertEqual(len(rows), 2)
        self.assertIsNotNone(flat)
        # T - 1 = 11 total positions (1 prompt position t=0 + 10 answer positions t=1..10); flat is answer-only!
        self.assertEqual(flat.shape, (10, 2))

        for r in rows:
            cat_sum = sum(v["n"] for v in r["by_category"].values())
            self.assertEqual(cat_sum, r["all_tokens"]["n"])
            self.assertGreater(r["by_category"]["prompt"]["n"], 0)
            self.assertGreater(r["by_category"]["formatting_delim"]["n"], 0)
            self.assertGreater(r["by_category"]["numeric_op"]["n"], 0)
            self.assertGreater(r["by_category"]["reasoning_prose"]["n"], 0)
            self.assertGreater(r["answer_tokens"]["mean_abs_delta"], 0.0)

        c_same = pb.temporal_corr_matrix(flat, flat)
        c_neg = pb.temporal_corr_matrix(flat, -flat)
        np.testing.assert_allclose(np.diag(c_same), [1.0, 1.0], atol=1e-5)
        np.testing.assert_allclose(np.diag(c_neg), [-1.0, -1.0], atol=1e-5)

    def test_b3_energy_matched_knockout_design(self) -> None:
        # Adversarial reproduction of Claude P1 #2: 4 layers x 300 neurons, 3 sparse survivors at top of Dense energy,
        # each with a high-energy, sparse-aligned same-layer neighbour that would otherwise land in both exact_control and aligned_25.
        rng = np.random.default_rng(42)
        energy = rng.exponential(scale=1e-4, size=(4, 300))
        down = {L: torch.randn(32, 300) for L in range(4)}
        sparse = [(1, 10), (2, 20), (3, 30)]
        for L, j in sparse:
            energy[L, j] = 10.0
            energy[L, j + 1] = 9.99  # immediate nearest-energy neighbour in same layer!
            down[L][:, j + 1] = down[L][:, j].clone()  # perfectly aligned with sparse survivor!

        design = pb.build_energy_matched_dense_knockout(energy, sparse, down, rlens_mats=None, final_layer=3, n_aligned=10)
        sets = [
            ("exact_sparse", {(L, j) for L, j in design["exact_sparse"]}),
            ("exact_sparse_control", {(L, j) for L, j in design["exact_sparse_control"]}),
            ("aligned_25", {(x[0], x[1]) for x in design["aligned_25"]}),
            ("control_25", {(x[0], x[1]) for x in design["control_25"]}),
        ]
        # Verify ALL 6 pairwise intersections are strictly empty
        for i in range(len(sets)):
            for k in range(i + 1, len(sets)):
                self.assertEqual(sets[i][1] & sets[k][1], set(), f"{sets[i][0]} overlaps {sets[k][0]}")
        self.assertGreater(design["aligned_mean_sub_cos"], design["control_mean_sub_cos"])
        # Verify _to_layer_dict deduplicates
        self.assertEqual(pb._to_layer_dict([[1, 5], [1, 5], [1, 2]]), {1: [2, 5]})

    def test_parse_lora_adapter_rejects_unrecognized_keys_and_modules_to_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ad1 = Path(tmp) / "bad_key"
            ad1.mkdir()
            (ad1 / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8.0}), encoding="utf-8")
            save_file({"base_model.model.lm_head.lora_A.weight": torch.randn(4, 32)}, str(ad1 / "adapter_model.safetensors"))
            with self.assertRaises(ValueError):
                pb.parse_lora_adapter(ad1)

            ad2 = Path(tmp) / "bad_mts"
            ad2.mkdir()
            (ad2 / "adapter_config.json").write_text(
                json.dumps({"r": 4, "lora_alpha": 8.0, "modules_to_save": ["lm_head"]}), encoding="utf-8"
            )
            save_file(
                {
                    "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": torch.randn(4, 32),
                    "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": torch.randn(64, 4),
                },
                str(ad2 / "adapter_model.safetensors"),
            )
            with self.assertRaises(ValueError):
                pb.parse_lora_adapter(ad2)

    def test_b4_effective_rank_detects_rank1_perturbation_and_sparse_r2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ad_dir = Path(tmp) / "lora_r1_last"
            model = _make_tiny_qwen(seed=4)
            # Construct an exact rank-1 perturbation ONLY on layer 1 down_proj so Δh_final lies strictly along 1 vector!
            ad_dir.mkdir(parents=True, exist_ok=True)
            (ad_dir / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1.0}), encoding="utf-8")
            b_vec = torch.randn(32, 1)
            b_vec = b_vec / b_vec.norm()
            a_vec = torch.randn(1, 64) * 0.5
            save_file(
                {
                    "base_model.model.model.layers.1.mlp.down_proj.lora_A.weight": a_vec,
                    "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight": b_vec,
                },
                str(ad_dir / "adapter_model.safetensors"),
            )
            items = [
                {"id": "q0", "prompt_ids": [1, 3], "prompt_tokens": 2,
                 "input_ids": [1, 3, 4, 5, 6, 7, 8, 9, 10, 2],
                 "labels": [-100, -100, 4, 5, 6, 7, 8, 9, 10, 2], "gold": "5"},
            ]
            res = pb.measure_final_hidden_effective_rank(model, ad_dir, items, sparse_subspace_basis=b_vec)
            self.assertAlmostEqual(res["participation_ratio"], 1.0, places=2)
            self.assertEqual(res["d90"], 1)
            self.assertAlmostEqual(res["sparse_r2_explained"], 1.0, places=3)

    def test_style_flags_and_token_categories(self) -> None:
        f1 = pb.text_style_flags("Given that **total** is \\[2+3=5\\], <<2+3=5>> #### 5")
        self.assertTrue(f1["latex"] and f1["bold"] and f1["calc_tag"] and f1["hash4"] and f1["given"])
        self.assertFalse(f1["repetition_loop"])
        f2 = pb.text_style_flags(" therefore" * 12)
        self.assertTrue(f2["repetition_loop"])
        self.assertEqual(pb.classify_token_str("hello", is_prompt=True), "prompt")
        self.assertEqual(pb.classify_token_str("\n\n", is_prompt=False), "formatting_delim")
        self.assertEqual(pb.classify_token_str("42", is_prompt=False), "numeric_op")
        self.assertEqual(pb.classify_token_str("Therefore", is_prompt=False), "reasoning_prose")

    def test_end_to_end_run_suite_all_5_stages_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = _make_tiny_qwen(seed=10)
            tok = _TinyTokenizer()
            # Install RewireMLP once to build synthetic on-disk sparse checkpoints
            tmp_rw = _make_tiny_qwen(seed=10)
            mods = rm.install(tmp_rw, rank=1, seed=42)

            def _save_sparse(dst_dir: Path, active: list[tuple[int, int]], scale: float) -> None:
                dst_dir.mkdir(parents=True, exist_ok=True)
                with torch.no_grad():
                    for m in mods:
                        m.rewire_log_alpha.fill_(-20.0)
                        m.rewire_B_gate.zero_()
                        m.rewire_B_up.zero_()
                    for L, j in active:
                        mods[L].rewire_log_alpha[j] = 20.0
                        mods[L].rewire_B_gate[j, 0] = scale
                        mods[L].rewire_B_up[j, 0] = -scale * 0.5
                st = {name: p.detach().cpu().contiguous() for name, p in rm.trainable_parameters(tmp_rw)}
                save_file(st, str(dst_dir / "rewire_state.safetensors"))

            _save_sparse(root / "gold_s42", [(0, 1), (1, 2)], 0.6)
            _save_sparse(root / "gold_s43", [(0, 1), (1, 5)], 0.7)
            _save_sparse(root / "k2_s42", [(0, 4), (1, 8)], 0.5)
            _save_sparse(root / "k2_s43", [(0, 4), (1, 9)], 0.55)
            _save_sparse(root / "offgrpo" / "checkpoints" / "checkpoint-32", [(0, 6), (1, 7)], 0.3)
            _save_sparse(root / "offgrpo" / "checkpoints" / "checkpoint-64", [(0, 6)], 0.4)

            _write_synthetic_lora(root / "dense_gold", model, seed=21)
            _write_synthetic_lora(root / "dense_k2", model, seed=22)
            _write_synthetic_lora(root / "dense_offgrpo", model, seed=23)
            _write_synthetic_lora(root / "dense_ongrpo", model, seed=24)

            val_items = [
                {"id": "q0", "prompt_ids": [1, 3], "prompt_tokens": 2,
                 "input_ids": [1, 3, 4, 5, 6, 7, 8, 2],
                 "labels": [-100, -100, 4, 5, 6, 7, 8, 2], "gold": "5"},
                {"id": "q1", "prompt_ids": [1, 4], "prompt_tokens": 2,
                 "input_ids": [1, 4, 9, 10, 11, 8, 2],
                 "labels": [-100, -100, 9, 10, 11, 8, 2], "gold": "5"},
            ]
            (root / "val_gold.json").write_text(json.dumps(val_items), encoding="utf-8")
            (root / "val_k2.json").write_text(json.dumps({"items": val_items}), encoding="utf-8")

            cfg = {
                "model_dir": str(root / "unused"),
                "val128_gold_items": str(root / "val_gold.json"),
                "val128_k2_targets": str(root / "val_k2.json"),
                "rlens_pt": "",
                "sparse_arms": {
                    "gold_r1_s42": {"target_kind": "gold", "ckpt_dir": str(root / "gold_s42")},
                    "gold_r1_s43": {"target_kind": "gold", "ckpt_dir": str(root / "gold_s43")},
                    "k2_r1_s42": {"target_kind": "k2", "ckpt_dir": str(root / "k2_s42")},
                    "k2_r1_s43": {"target_kind": "k2", "ckpt_dir": str(root / "k2_s43")},
                },
                "dense_adapters": {
                    "dense_gold": str(root / "dense_gold"),
                    "dense_k2": str(root / "dense_k2"),
                    "dense_offgrpo": str(root / "dense_offgrpo"),
                    "dense_ongrpo": str(root / "dense_ongrpo"),
                },
                "offgrpo_sparse_run_dir": str(root / "offgrpo"),
                "offgrpo_peek_steps": [32, 64],
            }
            out_dir = root / "out"
            pb.run_suite(cfg, out_dir, {"b1", "b2", "b3", "b4", "b5"}, batch_size=2, cap=5, model_and_tokenizer=(model, tok))

            for fname in (
                "shared_base_val128_stream.json",
                "b1_activation_shifts.json",
                "b2_sparse_ablations.json",
                "b3_dense_knockouts.json",
                "b4_dense_effective_rank.json",
                "b5_offgrpo_peek.json",
            ):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"missing output {fname}")
                self.assertGreater(p.stat().st_size, 50)

            b1 = json.loads((out_dir / "b1_activation_shifts.json").read_text())
            self.assertEqual(set(b1["arms"].keys()), {"gold_r1_s42", "gold_r1_s43", "k2_r1_s42", "k2_r1_s43"})
            self.assertIn("gold_r1_s43_vs_gold_r1_s42", b1["temporal_correlations"])
            self.assertIn("gold_r1_s43_vs_k2_r1_s42", b1["temporal_correlations"])

            b2 = json.loads((out_dir / "b2_sparse_ablations.json").read_text())
            self.assertEqual(len(b2["arms"]["gold_r1_s43"]["loo_ce_all"]), 2)

            b3 = json.loads((out_dir / "b3_dense_knockouts.json").read_text())
            self.assertEqual(set(b3["arms"].keys()), {"dense_k2", "dense_gold"})
            self.assertEqual(len(b3["arms"]["dense_k2"]["conditions"]), 5)

            b4 = json.loads((out_dir / "b4_dense_effective_rank.json").read_text())
            self.assertEqual(set(b4["arms"].keys()), {"dense_gold", "dense_k2", "dense_offgrpo", "dense_ongrpo"})
            self.assertIn("sparse_r2_explained", b4["arms"]["dense_k2"])

            b5 = json.loads((out_dir / "b5_offgrpo_peek.json").read_text())
            self.assertEqual(set(b5["steps"].keys()), {"32", "64"})

            # Verify resumability: completed stages are skipped when force=False
            t_mtimes = {f: (out_dir / f).stat().st_mtime_ns for f in ("b1_activation_shifts.json", "b5_offgrpo_peek.json")}
            pb.run_suite(cfg, out_dir, {"b1", "b2", "b3", "b4", "b5"}, batch_size=2, cap=5, force=False, model_and_tokenizer=(model, tok))
            for f, mt in t_mtimes.items():
                self.assertEqual((out_dir / f).stat().st_mtime_ns, mt)

            # Verify partial-crash resume (Claude P1 #1): simulate B2 crashing after 1 arm (complete=False)
            partial_b2 = {"complete": False, "arms": {"gold_r1_s42": {"sentinel": "kept_from_partial"}}}
            (out_dir / "b2_sparse_ablations.json").write_text(json.dumps(partial_b2), encoding="utf-8")
            pb.run_suite(cfg, out_dir, {"b2"}, batch_size=2, cap=5, force=False, model_and_tokenizer=(model, tok))
            resumed_b2 = json.loads((out_dir / "b2_sparse_ablations.json").read_text())
            self.assertTrue(resumed_b2["complete"])
            self.assertEqual(resumed_b2["arms"]["gold_r1_s42"], {"sentinel": "kept_from_partial"})
            self.assertEqual(set(resumed_b2["arms"].keys()), {"gold_r1_s42", "gold_r1_s43", "k2_r1_s42", "k2_r1_s43"})


if __name__ == "__main__":
    unittest.main()
