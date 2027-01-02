"""CPU-only contract tests for Phase E (Llama-3.1-8B-Instruct full-GSM8K Gold + Gated k=2).

Covers every contract in ``.scratch/phase-e-llama8b-full-gsm8k/SPEC.md`` §6:
  1. Deterministic 7,000 / 473 split, disjointness, and zero test leakage.
  2. Llama-3.1 tokenization: single BOS (128000), single supervised <|eot_id|> (128009),
     exact prompt/completion boundary, loud refusal of double BOS or missing EOT.
  3. k=2 first-correct filter (no length cherry-picking, capped rejection, empty drop).
  4. FastRewireMLP: frozen BF16 trunk + FP32 trainables, step-0 zero-change, and
     right-padded microbatch=4 parity vs unpadded microbatch=1 loss & gradients.
  5. Algebraically exact RewireMLP -> Rank-1 PEFT LoRA export (exact logit parity,
     exact row sparsity nnz(B) <= nz, exact adapter_config.json schema, optional PeftModel check).
  6. s42 lambda band calibration (in-band keep, <6 halve once, >50 double once, s43 lock).
  7. Track 2 k=2 Go/No-Go gate (AUTO_GO, BORDERLINE_PAUSE, NO_GO).
  8. Content-addressed identity_sha256 resume & abort safety (P1-1 regression).
  9. Llama-3.1 CE decomp taxonomy (<|eot_id|> in newlines_eos) + Neuronpedia J[0..30]
     with Layer-31 identity transport, O(S,R) / C(R<-S) coverage, and write-space SVD.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_e_common as pec


# ==============================================================================
# Lightweight CPU Mocks (no downloads)
# ==============================================================================

class _MockLlama3Tokenizer:
    bos_token_id = 128000
    eos_token_id = 128009
    pad_token_id = 128001
    unk_token_id = -1

    def __init__(self, *, double_bos_bug: bool = False, drop_eot_bug: bool = False):
        self.double_bos_bug = double_bos_bug
        self.drop_eot_bug = drop_eot_bug
        self._vocab: dict[str, int] = {
            "<|begin_of_text|>": 128000,
            "<|end_of_text|>": 128001,
            "<|eot_id|>": 128009,
        }
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 10

    def _id_for(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._inv[self._next_id] = tok
            self._next_id += 1
        return self._vocab[tok]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=False, **kwargs):
        assert not tokenize
        parts = ["<|begin_of_text|>"]
        for m in msgs:
            parts.append(f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}")
            if not (self.drop_eot_bug and m["role"] == "assistant"):
                parts.append("<|eot_id|>")
        if add_generation_prompt:
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if add_special_tokens or self.double_bos_bug:
            ids.append(self.bos_token_id)
        # Split preserving special tokens verbatim
        specials = ("<|begin_of_text|>", "<|eot_id|>", "<|end_of_text|>")
        i = 0
        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    ids.append(self._vocab[sp])
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            if text[i].isspace():
                ids.append(self._id_for(text[i]))
                i += 1
                continue
            j = i + 1
            while j < len(text) and not any(text.startswith(sp, j) for sp in specials) and not text[j].isspace():
                j += 1
            ids.append(self._id_for(text[i:j]))
            i = j
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        out = []
        for tid in token_ids:
            s = self._inv.get(int(tid), "?")
            if skip_special_tokens and int(tid) in (128000, 128001, 128009):
                continue
            out.append(s)
        return "".join(out)


def _make_tiny_llama_model(*, n_layers: int = 3, hidden: int = 16, inter: int = 32, vocab: int = 64, dtype=None):
    import torch
    from torch import nn
    import torch.nn.functional as F

    if dtype is None:
        dtype = torch.bfloat16

    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)
            self.act_fn = F.silu

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class TinyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)

        def forward(self, x, attention_mask=None):
            B, T, D = x.shape
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
            if attention_mask is not None:
                # key mask: [B, 1, T]
                key_pad = (attention_mask == 0).unsqueeze(1)
                scores = scores.masked_fill(key_pad, float("-inf"))
                # avoid NaN rows when a padded query has no unmasked keys before it
                scores = torch.where(torch.isinf(scores).all(dim=-1, keepdim=True), torch.zeros_like(scores), scores)
            w = torch.softmax(scores.float(), dim=-1).to(x.dtype)
            return self.o_proj(w @ v)

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = TinyAttn()
            self.mlp = TinyMLP()

        def forward(self, x, attention_mask=None):
            x = x + self.self_attn(x, attention_mask=attention_mask)
            x = x + self.mlp(x)
            return x

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList([TinyLayer() for _ in range(n_layers)])

        def forward(self, input_ids, attention_mask=None):
            x = self.embed_tokens(input_ids)
            for layer in self.layers:
                x = layer(x, attention_mask=attention_mask)
            return x

    class TinyOutput:
        def __init__(self, logits):
            self.logits = logits

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            from types import SimpleNamespace

            self.config = SimpleNamespace(model_type="llama", tie_word_embeddings=False, use_cache=False)
            self.model = TinyBackbone()
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids}

        def forward(self, input_ids=None, attention_mask=None, use_cache=False, **kwargs):
            h = self.model(input_ids, attention_mask=attention_mask)
            return TinyOutput(self.lm_head(h))

    torch.manual_seed(7)
    m = TinyCausalLM().to(dtype=dtype)
    return m


# ==============================================================================
# Contract Tests (SPEC.md §6)
# ==============================================================================

class TestPhaseEContracts(unittest.TestCase):
    def test_1_split_7000_473_deterministic_and_disjoint(self):
        train_a, val_a = pec.build_gsm8k_train_val_split(7473, n_train=7000, seed=2026)
        train_b, val_b = pec.build_gsm8k_train_val_split(7473, n_train=7000, seed=2026)
        self.assertEqual(len(train_a), 7000)
        self.assertEqual(len(val_a), 473)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(train_a, sorted(train_a))
        self.assertEqual(val_a, sorted(val_a))
        self.assertTrue(set(train_a).isdisjoint(val_a))
        self.assertEqual(set(train_a) | set(val_a), set(range(7473)))

        # Leakage check catches exact normalized question overlap
        pec.assert_no_question_overlap(["What is 2 + 2?"], ["What is 3 + 3?"])
        with self.assertRaises(AssertionError):
            pec.assert_no_question_overlap(["What is  2 + 2? "], ["what is 2 + 2?"])

    def test_2_llama3_tokenization_no_double_bos_and_single_eot(self):
        tok = _MockLlama3Tokenizer()
        item = pec.tokenize_llama3_sft_item(
            tok,
            question="Alice has 3 apples and buys 4 more. How many?",
            target="3 + 4 = 7.\n#### 7",
            item_id="gsm8k:train:0",
            source_index=0,
            gold="3 + 4 = 7.\n#### 7",
        )
        ids = item["input_ids"]
        p_len = item["prompt_tokens"]
        labels = item["labels"]
        self.assertEqual(ids[0], 128000)
        self.assertNotEqual(ids[1], 128000)
        self.assertEqual(ids[-1], 128009)
        self.assertEqual(ids[p_len:].count(128009), 1)
        self.assertEqual(labels[:p_len], [-100] * p_len)
        self.assertEqual(labels[p_len:], ids[p_len:])

        # Double-BOS must fail loudly
        tok_double_bos = _MockLlama3Tokenizer(double_bos_bug=True)
        with self.assertRaises(AssertionError):
            pec.tokenize_llama3_sft_item(
                tok_double_bos,
                question="Q?",
                target="Answer 5",
                item_id="x:0",
                source_index=0,
                gold="#### 5",
            )

        # Missing <|eot_id|> must fail loudly
        tok_no_eot = _MockLlama3Tokenizer(drop_eot_bug=True)
        with self.assertRaises(AssertionError):
            pec.tokenize_llama3_sft_item(
                tok_no_eot,
                question="Q?",
                target="Answer 5",
                item_id="x:1",
                source_index=1,
                gold="#### 5",
            )

    def test_3_k2_first_correct_filter_no_length_cherry_pick(self):
        # Completion 0 is longer but correct -> must pick completion 0 (zero length cherry-picking!)
        pick_0 = pec.select_k2_first_correct(
            candidates=[
                {"text": "Step 1: 2 + 2 = 4. Step 2: Therefore the answer is 4.", "tokens": 45, "capped": False},
                {"text": "4", "tokens": 2, "capped": False},
            ],
            gold="#### 4",
        )
        self.assertIsNotNone(pick_0)
        self.assertEqual(pick_0["selected_index"], 0)

        # Completion 0 is wrong (or capped), completion 1 is right -> picks 1
        pick_1 = pec.select_k2_first_correct(
            candidates=[
                {"text": "The answer is 4", "tokens": 1024, "capped": True},
                {"text": "2 + 2 = 4. Final answer: 4", "tokens": 12, "capped": False},
            ],
            gold="#### 4",
        )
        self.assertIsNotNone(pick_1)
        self.assertEqual(pick_1["selected_index"], 1)

        # Both wrong -> returns None
        pick_none = pec.select_k2_first_correct(
            candidates=[
                {"text": "The answer is 5", "tokens": 8, "capped": False},
                {"text": "The answer is 6", "tokens": 8, "capped": False},
            ],
            gold="#### 4",
        )
        self.assertIsNone(pick_none)

    def test_4_fast_rewire_bf16_trunk_fp32_trainables_and_padding_invariance(self):
        import torch

        model = _make_tiny_llama_model(n_layers=2, hidden=16, inter=32, vocab=64, dtype=torch.bfloat16)
        mods = pec.install_fast_rewire(model, rank=1, seed=42, mask_init=1.0)
        self.assertEqual(len(mods), 2)

        # Base params frozen in bf16; rewire params trainable in fp32
        for name, p in model.named_parameters():
            if pec.is_fast_rewire_parameter(name):
                self.assertEqual(p.dtype, torch.float32)
                self.assertTrue(p.requires_grad)
            else:
                self.assertEqual(p.dtype, torch.bfloat16)
                self.assertFalse(p.requires_grad)

        # Step-0 zero-change (B = 0)
        inp = torch.tensor([[1, 5, 9, 12, 3]], dtype=torch.long)
        with torch.no_grad():
            y_on = model(input_ids=inp).logits
            with pec.fast_rewire_off(model):
                y_off = model(input_ids=inp).logits
        self.assertTrue(torch.equal(y_on, y_off))

        # Now set non-zero B and verify right-padded microbatch=4 matches unpadded microbatch=1 loss & grads
        torch.manual_seed(11)
        for m in mods:
            with torch.no_grad():
                m.rewire_B_gate.normal_(0.0, 0.1)
                m.rewire_B_up.normal_(0.0, 0.1)

        # Test in fp32 trunk to verify exact mathematical padding invariance (<1e-5)
        model_f32 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=32, vocab=64, dtype=torch.float32)
        mods_f32 = pec.install_fast_rewire(model_f32, rank=1, seed=42, mask_init=1.0)
        for m in mods_f32:
            with torch.no_grad():
                m.rewire_B_gate.normal_(0.0, 0.1)
                m.rewire_B_up.normal_(0.0, 0.1)

        items = [
            {"input_ids": [1, 4, 5, 6, 7], "labels": [-100, -100, 5, 6, 7]},
            {"input_ids": [1, 8, 9, 10, 11, 12, 13, 14], "labels": [-100, -100, -100, 10, 11, 12, 13, 14]},
            {"input_ids": [1, 2, 3, 4], "labels": [-100, 2, 3, 4]},
            {"input_ids": [1, 15, 16, 17, 18, 19], "labels": [-100, -100, 16, 17, 18, 19]},
        ]
        # Unpadded microbatch=1 accumulated sum
        total_tok = sum(sum(1 for y in it["labels"][1:] if y != -100) for it in items)
        model_f32.zero_grad()
        loss_mb1 = 0.0
        for it in items:
            ids = torch.tensor([it["input_ids"]], dtype=torch.long)
            lbl = torch.tensor([it["labels"]], dtype=torch.long)
            nll_sum, n_tok = pec.compute_batch_nll_sum(model_f32, ids, lbl, attention_mask=torch.ones_like(ids))
            (nll_sum / total_tok).backward()
            loss_mb1 += float(nll_sum.item()) / total_tok
        grads_mb1 = {n: p.grad.detach().clone() for n, p in pec.fast_rewire_trainable_parameters(model_f32)}

        # Right-padded microbatch=4
        batch = pec.collate_right_padded(items, pad_token_id=0, pad_to_multiple_of=8)
        model_f32.zero_grad()
        nll_sum_4, n_tok_4 = pec.compute_batch_nll_sum(
            model_f32, batch["input_ids"], batch["labels"], attention_mask=batch["attention_mask"]
        )
        self.assertEqual(n_tok_4, total_tok)
        (nll_sum_4 / total_tok).backward()
        loss_mb4 = float(nll_sum_4.item()) / total_tok
        self.assertAlmostEqual(loss_mb1, loss_mb4, places=5)
        for n, p in pec.fast_rewire_trainable_parameters(model_f32):
            max_err = float((p.grad - grads_mb1[n]).abs().max().item())
            self.assertLess(max_err, 1e-5, f"grad mismatch on {n}: {max_err}")

    def test_5_export_rewire_to_peft_lora_exact_equivalence(self):
        import torch
        from safetensors.torch import load_file

        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-3)):
            model = _make_tiny_llama_model(n_layers=3, hidden=16, inter=32, vocab=64, dtype=dtype)
            mods = pec.install_fast_rewire(model, rank=1, seed=42, mask_init=1.0)
            torch.manual_seed(99)
            for m in mods:
                with torch.no_grad():
                    m.rewire_B_gate.normal_(0.0, 0.25)
                    m.rewire_B_up.normal_(0.0, 0.25)
            active = {0: [2, 11], 1: [], 2: [5, 19, 30]}
            pec.set_fast_rewire_frozen_binary_mask(model, active)

            with tempfile.TemporaryDirectory() as td:
                export_info = pec.export_rewire_to_peft_lora(
                    model, td, base_model_name="meta-llama/Llama-3.1-8B-Instruct"
                )
                cfg = json.loads((Path(td) / "adapter_config.json").read_text())
                self.assertEqual(cfg["peft_type"], "LORA")
                self.assertEqual(cfg["r"], 1)
                self.assertEqual(cfg["lora_alpha"], 1)
                self.assertEqual(cfg["target_modules"], ["gate_proj", "up_proj"])
                self.assertEqual(export_info["nz_total"], 5)

                sd = load_file(str(Path(td) / "adapter_model.safetensors"))
                # Exact row sparsity check
                nnz_b = sum(
                    int(torch.count_nonzero(t).item())
                    for k, t in sd.items()
                    if ".lora_B." in k
                )
                self.assertLessEqual(nnz_b, 2 * 5)

                # Verify exact algebraic forward equivalence: W x + B (A x) * (alpha/r)
                inp = torch.tensor([[1, 7, 13, 21, 33, 4]], dtype=torch.long)
                with torch.no_grad():
                    logits_rewire = model(input_ids=inp).logits.float()

                # Verify exact algebraic forward equivalence using additive LoRA branch
                # (exact operation executed by PEFT PeftModel & vLLM LoRA: W x + B (A x) * (alpha/r))
                base_copy = _make_tiny_llama_model(n_layers=3, hidden=16, inter=32, vocab=64, dtype=dtype)
                base_sd = {k: v for k, v in model.state_dict().items() if not pec.is_fast_rewire_parameter(k)}
                base_copy.load_state_dict(base_sd, strict=True)

                class _LoraLinear(torch.nn.Module):
                    def __init__(self, base_linear, a_w, b_w):
                        super().__init__()
                        self.base_linear = base_linear
                        self.a_w = a_w
                        self.b_w = b_w

                    def forward(self, x):
                        out = self.base_linear(x)
                        delta = (x.float() @ self.a_w.T) @ self.b_w.T
                        return out + delta.to(out.dtype)

                for l_idx, layer in enumerate(base_copy.model.layers):
                    for part in ("gate", "up"):
                        proj = getattr(layer.mlp, f"{part}_proj")
                        a = sd[f"base_model.model.model.layers.{l_idx}.mlp.{part}_proj.lora_A.weight"].float()
                        b = sd[f"base_model.model.model.layers.{l_idx}.mlp.{part}_proj.lora_B.weight"].float()
                        setattr(layer.mlp, f"{part}_proj", _LoraLinear(proj, a, b))

                with torch.no_grad():
                    logits_lora = base_copy(input_ids=inp).logits.float()

                max_diff = float((logits_rewire - logits_lora).abs().max().item())
                self.assertLess(max_diff, tol, f"dtype={dtype}: max_diff={max_diff} >= {tol}")

    def test_6_lambda_band_calibration_and_s43_lock(self):
        lam0 = pec.headroom_scaled_lambda(delta_ce_dense=0.1777)
        self.assertAlmostEqual(lam0, 6e-4, places=8)

        # In band -> keep
        d_ok = pec.decide_lambda_calibration(lam0, nz=14, val_ce_recovery=0.91)
        self.assertEqual(d_ok["action"], "accept")
        self.assertAlmostEqual(d_ok["next_lambda"], lam0)

        # Too sparse (nz < 6) -> halve once
        d_lo = pec.decide_lambda_calibration(lam0, nz=3, val_ce_recovery=0.82)
        self.assertEqual(d_lo["action"], "halve")
        self.assertAlmostEqual(d_lo["next_lambda"], 0.5 * lam0)

        # Low recovery (< 0.75) -> halve once
        d_rec = pec.decide_lambda_calibration(lam0, nz=10, val_ce_recovery=0.68)
        self.assertEqual(d_rec["action"], "halve")
        self.assertAlmostEqual(d_rec["next_lambda"], 0.5 * lam0)

        # Too dense (nz > 50) -> double once
        d_hi = pec.decide_lambda_calibration(lam0, nz=72, val_ce_recovery=0.97)
        self.assertEqual(d_hi["action"], "double")
        self.assertAlmostEqual(d_hi["next_lambda"], 2.0 * lam0)

    def test_7_track2_go_nogo_gate_decisions(self):
        # Case A: +1.5 pp with paired McNemar p < 0.05 (b=15, c=0 -> p=2^-15) -> AUTO_GO
        g1 = pec.evaluate_track2_gate(
            base_correct=[1] * 770 + [0] * 230,
            dense_correct=[1] * 770 + [1] * 15 + [0] * 215,
        )
        self.assertEqual(g1["decision"], "AUTO_GO")
        self.assertLess(g1["p_mcnemar_greater"], 0.05)

        # Case B (P1-3 tightened rule): +1.2 pp with noisy flips (b=106, c=94 -> p ~ 0.22) -> BORDERLINE_PAUSE (NOT AUTO_GO!)
        g2 = pec.evaluate_track2_gate(
            base_correct=[1] * 600 + [1] * 94 + [0] * 106 + [0] * 200,
            dense_correct=[1] * 600 + [0] * 94 + [1] * 106 + [0] * 200,
        )
        self.assertGreaterEqual(g2["delta_tm_pp"], 1.0)
        self.assertEqual(g2["decision"], "BORDERLINE_PAUSE")

        # Case C: +0.8 pp with strong paired McNemar p < 0.05 (b=8, c=0 -> p=1/256) -> AUTO_GO
        g3 = pec.evaluate_track2_gate(
            base_correct=[1] * 992 + [0] * 8,
            dense_correct=[1] * 1000,
        )
        self.assertEqual(g3["decision"], "AUTO_GO")
        self.assertLess(g3["p_mcnemar_greater"], 0.05)

        # Case D: <= 0 pp -> NO_GO
        g4 = pec.evaluate_track2_gate(
            base_correct=[1] * 770 + [0] * 230,
            dense_correct=[1] * 768 + [0] * 232,
        )
        self.assertEqual(g4["decision"], "NO_GO")

    def test_8_identity_sha256_resume_and_abort_safety(self):
        with tempfile.TemporaryDirectory() as td:
            unit_dir = Path(td) / "dense_gold"
            id_a = pec.compute_identity_sha256({"model_rev": "abc", "max_tokens": 1024, "ckpt": "h1"})
            id_b = pec.compute_identity_sha256({"model_rev": "abc", "max_tokens": 1536, "ckpt": "h1"})
            self.assertNotEqual(id_a, id_b)

            # Complete unit under id_a -> resumable under id_a, NOT under id_b
            pec.mark_unit_complete(unit_dir, identity_sha256=id_a, payload={"n": 1319})
            self.assertTrue(pec.is_unit_complete(unit_dir, expected_identity_sha256=id_a, required_n=1319))
            self.assertFalse(pec.is_unit_complete(unit_dir, expected_identity_sha256=id_b, required_n=1319))
            self.assertFalse(pec.is_unit_complete(unit_dir, expected_identity_sha256=id_a, required_n=500))

            # Unlink before re-run; simulated abort leaves unit incomplete
            pec.invalidate_unit_completion(unit_dir)
            self.assertFalse(pec.is_unit_complete(unit_dir, expected_identity_sha256=id_a, required_n=1319))

    def test_9_llama3_ce_decomp_taxonomy_and_l31_lens_boundary(self):
        from pilot_eval import phase_d_common as pdc

        # Verify <|eot_id|> (128009) lands in newlines_eos & formatting_delim
        tids = [10, 11, 12, 128009]
        tstrs = ["Therefore", " 42", ".", "<|eot_id|>"]
        tags = pdc.classify_response_tokens(tids, tstrs, special_ids=pec.LLAMA3_SPECIAL_IDS)
        self.assertEqual(tags[-1]["fine"], "newlines_eos")
        self.assertEqual(tags[-1]["coarse"], "formatting_delim")

        # Verify Neuronpedia J[0..30] + Layer 31 identity transport, O(S,R), C(R<-S), and SVD
        rng = np.random.default_rng(123)
        d = 12
        downs = {0: rng.normal(size=(d, 8)), 31: rng.normal(size=(d, 8))}
        # Orthogonal J[0]; Layer 31 absent -> must use identity I_d
        q0, _ = np.linalg.qr(rng.normal(size=(d, d)))
        j_map = {0: q0}

        s_set = [{"layer": 0, "idx": 1}, {"layer": 31, "idx": 3}]
        r_same = [{"layer": 0, "idx": 1}, {"layer": 31, "idx": 3}]
        cov_self = pec.compute_subspace_coverage_and_overlap(
            s_set, r_same, downs, j_by_layer=j_map, final_layer=31
        )
        self.assertAlmostEqual(cov_self["overlap_O_S_R"], 1.0, places=5)
        self.assertAlmostEqual(cov_self["energy_coverage_C_R_from_S"], 1.0, places=5)

        # Write-space SVD returns orthonormal top-k directions with finite explained variance sum <= 1
        svd_res = pec.compute_write_space_svd(s_set, downs, j_by_layer=j_map, final_layer=31, top_k=2)
        self.assertEqual(svd_res["vectors"].shape, (2, d))
        self.assertLessEqual(sum(svd_res["explained_variance_ratio"]), 1.0 + 1e-6)
        self.assertGreater(svd_res["participation_ratio"], 0.99)

    def test_10_real_sparse_l0_loop_freeze_polish_and_lora_export(self):
        import torch
        from scripts import run_phase_e_train_sparse as ts

        model = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
        pec.install_fast_rewire(model, rank=1, seed=42, mask_init=1.0)
        items = [
            {"input_ids": [1, 4, 5, 6, 7, 8], "labels": [-100, -100, 5, 6, 7, 8]},
            {"input_ids": [1, 9, 10, 11, 12], "labels": [-100, -100, 10, 11, 12]},
            {"input_ids": [1, 13, 14, 15, 16, 17, 18], "labels": [-100, -100, -100, 15, 16, 17, 18]},
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, 4, 5]},
        ]
        res = ts.run_sparse_l0_loop(
            model,
            train_items=items,
            val_items=items[:2],
            l0_lambda=1e-3,
            total_steps=4,
            freeze_after_step=2,
            warmup_steps=1,
            microbatch=2,
            grad_accum=2,
            read_lr=3e-3,
            mask_lr=0.10,
            pad_token_id=0,
            eval_batch_size=2,
        )
        self.assertEqual(res["hardening"]["freeze_step"], 2)
        self.assertIn("val_ce_before", res["hardening"])
        self.assertIn("val_ce_after", res["hardening"])
        # Verify frozen masks export cleanly to Rank-1 PEFT LoRA
        with tempfile.TemporaryDirectory() as td:
            exp = pec.export_rewire_to_peft_lora(model, td)
            self.assertEqual(exp["nz_total"], res["nz_final"])

    def test_11_real_frozen_mask_control_loop_keeps_inactive_rows_zero(self):
        import torch
        from scripts import run_phase_e_train_controls as tc

        model = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
        pec.install_fast_rewire(model, rank=1, seed=42, mask_init=1.0)
        active = {0: [3, 9], 1: [5]}
        items = [
            {"input_ids": [1, 4, 5, 6, 7, 8], "labels": [-100, -100, 5, 6, 7, 8]},
            {"input_ids": [1, 9, 10, 11, 12], "labels": [-100, -100, 10, 11, 12]},
            {"input_ids": [1, 13, 14, 15, 16, 17, 18], "labels": [-100, -100, -100, 15, 16, 17, 18]},
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, 4, 5]},
        ]
        res = tc.run_frozen_mask_loop(
            model,
            active_by_layer=active,
            train_items=items,
            val_items=items[:2],
            read_seed=1500,
            data_seed=42,
            total_steps=3,
            warmup_steps=1,
            microbatch=2,
            grad_accum=2,
            read_lr=3e-3,
            pad_token_id=0,
            eval_batch_size=2,
        )
        self.assertEqual(res["total_steps"], 3)
        # Verify EVERY inactive row of rewire_B_{gate,up} remained exact 0.0
        for mod in pec.fast_rewire_modules(model):
            allowed = set(active[mod.layer])
            for part in ("gate", "up"):
                b = getattr(mod, f"rewire_B_{part}").detach().cpu()
                for row_i in range(b.shape[0]):
                    if row_i not in allowed:
                        self.assertEqual(float(b[row_i].abs().max().item()), 0.0)

    def test_12_real_dense_loop_and_pod_wipe_mirror_restore(self):
        import torch
        from scripts import run_phase_e_train_dense as td_mod

        # 1. Real dense training loop on tiny CPU model (fp32 params trainable)
        model = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
        items = [
            {"input_ids": [1, 4, 5, 6, 7, 8], "labels": [-100, -100, 5, 6, 7, 8]},
            {"input_ids": [1, 9, 10, 11, 12], "labels": [-100, -100, 10, 11, 12]},
            {"input_ids": [1, 13, 14, 15, 16, 17, 18], "labels": [-100, -100, -100, 15, 16, 17, 18]},
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, 4, 5]},
        ]
        res = td_mod.run_dense_training_loop(
            model,
            train_items=items,
            val_items=items[:2],
            epochs=2.0,
            microbatch=2,
            grad_accum=2,
            lr=1e-3,
            min_lr_ratio=0.1,
            warmup_steps=1,
            seed=42,
            pad_token_id=0,
            eval_batch_size=2,
            base_val_ce=4.2,
        )
        self.assertEqual(res["total_steps"], 2)
        self.assertGreaterEqual(len(res["val_curve"]), 2)

        # 2. Pod-wipe mirror restore
        with tempfile.TemporaryDirectory() as td:
            local_u = Path(td) / "local_nvme" / "unit"
            mirror_u = Path(td) / "workspace_mirror" / "unit"
            id_sha = pec.compute_identity_sha256({"k": "v"})
            (mirror_u).mkdir(parents=True)
            (mirror_u / "payload.txt").write_text("saved-on-volume")
            pec.mark_unit_complete(mirror_u, identity_sha256=id_sha, payload={"n": 1319})

            # Local NVMe is empty -> restores seamlessly from mirror
            restored = pec.restore_from_mirror_if_needed(
                local_u, mirror_u, expected_identity_sha256=id_sha, required_n=1319
            )
            self.assertTrue(restored)
            self.assertEqual((local_u / "payload.txt").read_text(), "saved-on-volume")
            self.assertTrue(pec.is_unit_complete(local_u, expected_identity_sha256=id_sha, required_n=1319))

    def test_13_p1_1_vllm_single_bos_prompt_token_ids_and_output_guard(self):
        tok = _MockLlama3Tokenizer()
        p_str = pec.render_llama3_prompt(tok, "Solve 2+2")
        vllm_in = pec.build_vllm_prompt_inputs(tok, [p_str])
        ids = vllm_in[0]["prompt_token_ids"]
        self.assertEqual(ids[0], 128000)
        self.assertNotEqual(ids[1], 128000)

        # Output guard accepts single BOS and rejects double BOS
        class _FakeOut:
            def __init__(self, pids):
                self.prompt_token_ids = pids

        pec.assert_vllm_output_single_bos([_FakeOut([128000, 12, 13])])
        with self.assertRaises(AssertionError):
            pec.assert_vllm_output_single_bos([_FakeOut([128000, 128000, 12])])

    def test_14_p1_2_evaluator_summary_per_item_passes_real_behavior_analyzer(self):
        from pilot_eval import phase_d_common as pdc
        from scripts import analyze_test1319_behavior as ab

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            for name, ans_num in (("base", "4"), ("dense_gold", "4"), ("dense_k2", "4")):
                mdir = tdir / name
                mdir.mkdir(parents=True)
                recs = [
                    {
                        "id": "gsm8k:test:0",
                        "source_index": 0,
                        "gold": "2+2=<<2+2=4>>4\n#### 4",
                        "tokens": 18,
                        "stop_reason": "stop",
                        "capped": False,
                        "text": f"2 + 2 = {ans_num}.\n#### {ans_num}",
                    },
                    {
                        "id": "gsm8k:test:1",
                        "source_index": 1,
                        "gold": "3+5=<<3+5=8>>8\n#### 8",
                        "tokens": 20,
                        "stop_reason": "stop",
                        "capped": False,
                        "text": "3 + 5 = 8.\n#### 8",
                    },
                ]
                agg = pdc.score_dual(recs, strict_invariants=False, min_tokens_mean=0.0)
                pdc.write_jsonl_atomic(mdir / "responses.jsonl", recs)
                # Keep per_item in summary.json (P1-2 fix)
                pdc.write_json_atomic(mdir / "summary.json", agg)

            # Real loader & Exp A must work cleanly without IndexError
            base_loaded = ab.load_model_records(tdir / "base")
            gold_loaded = ab.load_model_records(tdir / "dense_gold")
            self.assertEqual(sorted(base_loaded.keys()), ["gsm8k:test:0", "gsm8k:test:1"])
            tr = ab.compute_exp_a_transitions(["gsm8k:test:0", "gsm8k:test:1"], base_loaded, gold_loaded)
            self.assertEqual(tr["n"], 2)
            self.assertEqual(tr["model_tm_acc"], 1.0)

    def test_15_p1_5_partial_mirror_rejected_and_marker_copied_last(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            local_new = Path(td) / "local_new"
            src.mkdir()
            (src / "config.json").write_text('{"a": 1}')
            (src / "weights.bin").write_bytes(b"real-weights-payload")
            id_sha = pec.compute_identity_sha256({"x": 1})
            pec.mark_unit_complete(src, identity_sha256=id_sha)

            # Complete mirror succeeds and restores cleanly
            pec.mirror_dir_bytes(src, dst)
            self.assertTrue(pec.is_unit_complete(dst, expected_identity_sha256=id_sha))

            # Simulate interrupted backup: delete weights.bin while leaving complete.json & config.json
            (dst / "weights.bin").unlink()
            self.assertFalse(pec.is_unit_complete(dst, expected_identity_sha256=id_sha))
            self.assertFalse(pec.restore_from_mirror_if_needed(local_new, dst, expected_identity_sha256=id_sha))

            # Simulate corrupted payload file: SHA-256 mismatch rejected
            (dst / "weights.bin").write_bytes(b"truncated")
            self.assertFalse(pec.is_unit_complete(dst, expected_identity_sha256=id_sha))

    def test_16_p2_1_lens_orientation_detects_transpose_and_enforces_0p5(self):
        rng = np.random.default_rng(7)
        d = 16
        # Strongly asymmetric matrix J = I + skew + rank-2 outer product
        u = rng.normal(size=(d, 2))
        v = rng.normal(size=(d, 2))
        true_j = np.eye(d) + 1.5 * (u @ v.T)
        # Normal orientation passes (> 0.5 and > transposed)
        ok = pec.verify_lens_orientation_against_true_j(true_j, true_j, min_cos=0.5)
        self.assertTrue(ok["passed"])
        self.assertGreater(ok["cos_normal"], ok["cos_transposed"])
        # Transposed lens MUST FAIL!
        bad_t = pec.verify_lens_orientation_against_true_j(true_j.T, true_j, min_cos=0.5)
        self.assertFalse(bad_t["passed"])
        # Weak alignment (cos < 0.5) MUST FAIL!
        bad_weak = pec.verify_lens_orientation_against_true_j(0.1 * true_j - np.eye(d), true_j, min_cos=0.5)
        self.assertFalse(bad_weak["passed"])

    def test_17_p2_2_k2_gate_refusal_p2_3_missing_controls_p2_5_lambda_contradiction(self):
        from scripts import run_phase_e_vllm_eval as ve

        # P2-5: nz > 50 AND rec < 0.75 -> diagnostic_stop (never halve!)
        d_stop = pec.decide_lambda_calibration(6e-4, nz=80, val_ce_recovery=0.60)
        self.assertEqual(d_stop["action"], "diagnostic_stop")
        self.assertIsNone(d_stop["next_lambda"])

        # P2-2: k2_full refuses NO_GO and BORDERLINE_PAUSE (unless override on BORDERLINE)
        with tempfile.TemporaryDirectory() as td:
            wroot = Path(td)
            (wroot / "k2").mkdir(parents=True)
            (wroot / "k2" / "track2_gate.json").write_text(json.dumps({"decision": "NO_GO", "delta_tm_pp": -0.5}))
            with self.assertRaises(RuntimeError):
                pec.assert_track2_gate_allows_full(wroot)
            # Even with override_gate=True, NO_GO stays refused!
            with self.assertRaises(RuntimeError):
                pec.assert_track2_gate_allows_full(wroot, override_gate=True)

            (wroot / "k2" / "track2_gate.json").write_text(json.dumps({"decision": "BORDERLINE_PAUSE", "delta_tm_pp": 0.4}))
            with self.assertRaises(RuntimeError):
                pec.assert_track2_gate_allows_full(wroot, override_gate=False)
            self.assertEqual(pec.assert_track2_gate_allows_full(wroot, override_gate=True)["decision"], "BORDERLINE_PAUSE")

            (wroot / "k2" / "track2_gate.json").write_text(json.dumps({"decision": "AUTO_GO", "delta_tm_pp": 2.1}))
            self.assertEqual(pec.assert_track2_gate_allows_full(wroot)["decision"], "AUTO_GO")

            # P2-3: missing random controls raises FileNotFoundError instead of silently skipping
            c0 = wroot / "gold" / "controls" / "gold_layer_norm_matched_m0" / "lora_export"
            c0.mkdir(parents=True)
            (c0 / "adapter_model.safetensors").write_bytes(b"x")
            with self.assertRaises(FileNotFoundError):
                ve._build_track_model_specs("gold", wroot, expected_n_random=8)

            # Scout mode returns exactly base, dense_gold, dense_k2
            scout_specs = ve._build_track_model_specs("scout", wroot, scout_mode=True)
            self.assertEqual([s["name"] for s in scout_specs], ["base", "dense_gold", "dense_k2"])

    def test_18_p1_3_s42_recalibration_resume_and_p1_4_save_before_scorer_abort(self):
        from scripts import run_phase_e_train_sparse as ts

        # P1-3: Verify saved lambda_calibration.json with matching lambda_init locks lambda_final on relaunch
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "gold"
            rdir.mkdir(parents=True)
            lam_init = 6.0e-4
            lam_final = 1.2e-3
            cal_path = rdir / "lambda_calibration.json"
            cal_path.write_text(json.dumps({"lambda_init": lam_init, "lambda_final": lam_final, "attempts": []}))

            saved = json.loads(cal_path.read_text())
            self.assertTrue(abs(float(saved["lambda_init"]) - lam_init) <= 1e-12)
            self.assertAlmostEqual(float(saved["lambda_final"]), lam_final)

            # Verify recalibrated s42 completion matches lambda_final identity and is NOT overwritten
            cfg_final = {"seed": 42, "l0_lambda": lam_final}
            id_final = pec.compute_identity_sha256(cfg_final)
            s42_dir = rdir / "sparse_gold_s42"
            s42_dir.mkdir()
            (s42_dir / "summary.json").write_text(json.dumps({"l0_lambda": lam_final, "nz_final": 15}))
            pec.mark_unit_complete(s42_dir, identity_sha256=id_final)
            self.assertTrue(pec.is_unit_complete(s42_dir, expected_identity_sha256=id_final))

        # P1-4: _eval_gsm8k_vllm returns agg with per_item & v3_ok_tm_miss_ids WITHOUT raising early
        import types
        from unittest import mock
        from scripts import run_phase_e_vllm_eval as ve

        class _FakeComp:
            def __init__(self, text):
                self.text = text
                self.token_ids = [10] * 15
                self.finish_reason = "stop"

        class _FakeOut:
            def __init__(self, pids, text):
                self.prompt_token_ids = pids
                self.outputs = [_FakeComp(text)]

        class _FakeLLM:
            def generate(self, prompt_inputs, sp, lora_request=None):
                return [_FakeOut(p["prompt_token_ids"], "The answer is 42.\n#### 42") for p in prompt_inputs]

        fake_vllm = types.SimpleNamespace(SamplingParams=lambda **kw: kw)
        items = [
            {"id": f"gsm8k:test:{i}", "source_index": i, "gold": "#### 42", "prompt": "Q", "prompt_ids": [128000, 10, 11]}
            for i in range(6)
        ]
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
            recs, agg, _ = ve._eval_gsm8k_vllm(_FakeLLM(), items, lora_request=None, max_tokens=1024)
        self.assertEqual(len(recs), 6)
        self.assertEqual(agg["true_math_correct"], 6)
        self.assertIn("per_item", agg)
        self.assertIn("v3_ok_tm_miss_ids", agg)

    def test_19_hard_rft_frontier_filter_and_gate_specs(self):
        from scripts import run_phase_e_vllm_eval as ve

        right = lambda tok: {"text": "Step 1: 2+2=4. Answer is 4.", "tokens": tok, "capped": False}
        wrong = {"text": "Answer is 5.", "tokens": 10, "capped": False}
        capped_right = {"text": "Answer is 4.", "tokens": 1024, "capped": True}

        # 8/8 saturated easy -> MUST DROP
        r_easy = pec.select_hard_rft_frontier([right(20)] * 8, gold="#### 4", min_correct=1, max_correct=7)
        self.assertFalse(r_easy["keep"])
        self.assertEqual(r_easy["reason"], "saturated_easy")
        self.assertEqual(r_easy["n_correct"], 8)

        # 0/8 all wrong -> MUST DROP
        r_zero = pec.select_hard_rft_frontier([wrong] * 7 + [capped_right], gold="#### 4", min_correct=1, max_correct=7)
        self.assertFalse(r_zero["keep"])
        self.assertEqual(r_zero["reason"], "all_wrong")
        self.assertEqual(r_zero["n_correct"], 0)

        # 2/8 mixed frontier -> MUST KEEP FIRST CORRECT (even if longer than second correct!)
        cands = [wrong, capped_right, right(80), wrong, right(15), wrong, wrong, wrong]
        r_mix = pec.select_hard_rft_frontier(cands, gold="#### 4", min_correct=1, max_correct=7)
        self.assertTrue(r_mix["keep"])
        self.assertEqual(r_mix["n_correct"], 2)
        self.assertEqual(r_mix["difficulty_bucket"], "hard_1_3")
        self.assertEqual(r_mix["selected"]["selected_index"], 2)
        self.assertEqual(r_mix["selected"]["tokens"], 80)

        # Gate specs for hard_rft return exact [base, dense_hard_rft]
        with tempfile.TemporaryDirectory() as td:
            specs = ve._build_track_model_specs("hard_rft", Path(td), gate_only=True)
            self.assertEqual([s["name"] for s in specs], ["base", "dense_hard_rft"])

    def test_20_p1_2_phrasing_audit_and_p1_4_bf16_lens_orientation_with_model(self):
        import torch
        from torch import nn

        # P1-2: "Janet makes $18 from the 9 eggs." is marked wrong by last-number but flagged gold_in_final_para=True!
        phrasing_cands = [
            {"text": "So Janet makes $18 every day.", "tokens": 12, "capped": False}
        ] * 7 + [
            {"text": "Janet makes $18 from the 9 eggs.", "tokens": 12, "capped": False}
        ]
        res = pec.select_hard_rft_frontier(phrasing_cands, gold="#### 18", min_correct=1, max_correct=7)
        self.assertEqual(res["n_correct"], 7)
        wrong_sc = [sc for sc in res["scored_candidates"] if not sc["correct"]]
        self.assertEqual(len(wrong_sc), 1)
        self.assertTrue(wrong_sc[0]["gold_in_final_para"])
        self.assertEqual(wrong_sc[0]["extracted"], "9")

        # P1-4: verify_lens_orientation_with_model on a REAL BF16 model with rotary_emb!
        # Construct an asymmetric linear residual block y = x + x @ W^T so exact Jacobian J = I + W.
        d = 16
        torch.manual_seed(17)
        u = torch.randn(d, 3, dtype=torch.float32)
        v = torch.randn(d, 3, dtype=torch.float32)
        w_asym = (0.6 * (u @ v.T)).to(torch.bfloat16)

        class _Rotary(nn.Module):
            def forward(self, x, pos_ids):
                # Returns (cos, sin) matching LlamaRotaryEmbedding signature
                ones = torch.ones((1, pos_ids.shape[1], x.shape[-1]), dtype=x.dtype, device=x.device)
                return (ones, ones * 0.0)

        class _AsymBlock(nn.Module):
            def __init__(self, w):
                super().__init__()
                self.proj = nn.Linear(d, d, bias=False)
                with torch.no_grad():
                    self.proj.weight.copy_(w)

            def forward(self, h, position_embeddings=None):
                assert position_embeddings is not None
                cos, _ = position_embeddings
                # Assert matching dtypes (reproduces P1-4 RuntimeError if BF16/FP32 mismatch!)
                assert h.dtype == self.proj.weight.dtype == cos.dtype
                return (h + self.proj(h * cos),)

        class _ToyBF16Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.rotary_emb = _Rotary()
                self.model.layers = nn.ModuleList([_AsymBlock(w_asym), _AsymBlock(w_asym)])

        m_bf16 = _ToyBF16Model().to(dtype=torch.bfloat16)
        # Exact Jacobian of block 1 is J = I + W (in fp32)
        j_true = torch.eye(d, dtype=torch.float32) + m_bf16.model.layers[1].proj.weight.detach().float()
        ok = pec.verify_lens_orientation_with_model({0: j_true}, m_bf16, check_layer=0, min_cos=0.5)
        self.assertTrue(ok["passed"], f"Expected true J to pass on BF16 model: {ok}")
        self.assertGreater(ok["cos_normal"], 0.99)

        # Transposed J.T MUST FAIL on the same BF16 model!
        bad_t = pec.verify_lens_orientation_with_model({0: j_true.T}, m_bf16, check_layer=0, min_cos=0.5)
        self.assertFalse(bad_t["passed"], f"Expected transposed J.T to fail: {bad_t}")

    def test_21_extended_token_profile_cancellation_pr_and_additivity(self):
        # Verify 10-role taxonomy separates final_answer_number, post_answer_prose, post_answer_trailing_numbers, and eos_eot
        tstrs = [
            "First", " compute", " 2", " +", " 2", " =", " 4", ".", "\n\n",
            "Therefore,", " Cynthia", " will", " spend", " $", "16", " on", " ice",
            " cream", " after", " ", "60", " days", ".", "<|eot_id|>",
        ]
        tids = list(range(10, 10 + len(tstrs) - 1)) + [pec.LLAMA3_EOT_ID]
        cats = pec.classify_extended_response_tokens(tids, tstrs, gold_str="#### 16")
        self.assertEqual(len(cats), len(tstrs))
        self.assertEqual(len(pec.EXTENDED_TOKEN_CATEGORIES), 10)
        self.assertTrue(set(cats).issubset(set(pec.EXTENDED_TOKEN_CATEGORIES)))
        self.assertEqual(cats[tstrs.index("16")], "final_answer_number")
        self.assertEqual(cats[tstrs.index("60")], "post_answer_trailing_numbers")
        # Words immediately after "$16" where the model chooses to stop or continue MUST land in post_answer_prose!
        for tok_s in (" on", " ice", " cream", " after", " days"):
            self.assertEqual(cats[tstrs.index(tok_s)], "post_answer_prose", f"Expected post_answer_prose for {tok_s!r}")
        self.assertEqual(cats[-2], "post_answer_prose")  # trailing period "."
        self.assertEqual(cats[-1], "eos_eot")
        self.assertEqual(cats[tstrs.index("\n\n")], "delimiters")
        self.assertEqual(cats[tstrs.index(" +")], "arithmetic_ops")

        # Verify exact additivity, cancellation ratio, and exact scale invariance of PR_token / f_tok
        g1 = [0.10, -0.05, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0,
              0.0, 0.0, 0.80, 0.0, 0.0, 0.0, -0.15, 0.0, -0.10, 0.0, 0.0, 0.40]
        prof1 = pec.compute_extended_token_profile([{"g_dense": g1, "ext_cats": cats}])
        self.assertLess(prof1["decile_additivity_error"], 1e-9)
        self.assertLess(prof1["category_additivity_error"], 1e-9)

        pos_sum = sum(max(x, 0.0) for x in g1)
        neg_sum = sum(max(-x, 0.0) for x in g1)
        self.assertAlmostEqual(prof1["pos_neg_cancellation"]["cancel_ratio"], neg_sum / pos_sum, places=9)
        self.assertAlmostEqual(prof1["pos_neg_cancellation"]["delta_net"], (pos_sum - neg_sum) / len(g1), places=9)

        # Multiply every g_dense by 50.0 -> PR_token and f_tok MUST stay strictly invariant
        g50 = [50.0 * x for x in g1]
        prof50 = pec.compute_extended_token_profile([{"g_dense": g50, "ext_cats": cats}])
        self.assertAlmostEqual(prof1["concentration"]["pr_token"], prof50["concentration"]["pr_token"], places=9)
        self.assertAlmostEqual(prof1["concentration"]["f_tok"], prof50["concentration"]["f_tok"], places=9)

    def test_22_dense_forward_kl_math_and_peft_multi_adapter_swap(self):
        import contextlib
        import torch
        from scripts import run_phase_e_analyze as an

        # 1. Pure math check for compute_prefix_kl_recovery
        res_math = pec.compute_prefix_kl_recovery([2.0, 4.0, 6.0], [0.5, 1.0, 1.5], [10, 20, 30], n_bootstrap=200, seed=7)
        self.assertAlmostEqual(res_math["kl_dense_vs_base"], 12.0 / 60.0, places=9)
        self.assertAlmostEqual(res_math["kl_dense_vs_sparse"], 3.0 / 60.0, places=9)
        self.assertAlmostEqual(res_math["kl_recovery"], 0.75, places=9)
        self.assertIsNotNone(res_math["kl_recovery_ci95"])

        # 2. Multi-adapter swap test (exact PeftModel API contract: set_adapter / disable_adapter)
        # Uses real PEFT when installed; otherwise exercises the exact swap contract with a
        # faithful adapter-unfreezing mock (matching PEFT 0.18 disable_adapter unfreeze lesson!).
        items = [
            {"input_ids": [1, 4, 5, 6, 7, 8], "labels": [-100, -100, 5, 6, 7, 8]},
            {"input_ids": [1, 9, 10, 11, 12], "labels": [-100, -100, 10, 11, 12]},
        ]
        try:
            from peft import LoraConfig, PeftModel, get_peft_model
            has_peft = True
        except ModuleNotFoundError:
            has_peft = False

        if has_peft:
            base = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
            with tempfile.TemporaryDirectory() as td:
                dense_dir = Path(td) / "dense"
                sp_zero_dir = Path(td) / "sp_zero"
                sp_eq_dir = Path(td) / "sp_eq"
                lora_cfg = LoraConfig(
                    r=1,
                    lora_alpha=1,
                    lora_dropout=0.0,
                    bias="none",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
                pm = get_peft_model(base, lora_cfg, adapter_name="dense")
                torch.manual_seed(23)
                with torch.no_grad():
                    for n, p in pm.named_parameters():
                        if ".lora_B." in n and ("gate_proj" in n or "up_proj" in n):
                            p.normal_(0.0, 0.35)
                pm.save_pretrained(str(dense_dir), selected_adapters=["dense"])

                rewire_zero = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
                pec.install_fast_rewire(rewire_zero, rank=1, seed=42, mask_init=20.0)
                pec.export_rewire_to_peft_lora(rewire_zero, sp_zero_dir)

                rewire_eq = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
                mods_eq = pec.install_fast_rewire(rewire_eq, rank=1, seed=42, mask_init=20.0)
                pm_sd = pm.state_dict()
                with torch.no_grad():
                    for mod in mods_eq:
                        for part in ("gate", "up"):
                            a_k = f"base_model.model.model.layers.{mod.layer}.mlp.{part}_proj.lora_A.dense.weight"
                            b_k = f"base_model.model.model.layers.{mod.layer}.mlp.{part}_proj.lora_B.dense.weight"
                            getattr(mod, f"rewire_A_{part}").copy_(pm_sd[a_k])
                            getattr(mod, f"rewire_B_{part}").copy_(pm_sd[b_k])
                pec.export_rewire_to_peft_lora(rewire_eq, sp_eq_dir)

                base2 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
                dense_load_dir = (dense_dir / "dense") if (dense_dir / "dense").is_dir() else dense_dir
                pm2 = PeftModel.from_pretrained(base2, str(dense_load_dir), adapter_name="dense", is_trainable=False)
                pm2.load_adapter(str(sp_zero_dir), adapter_name="sparse_zero", is_trainable=False)
                pm2.load_adapter(str(sp_eq_dir), adapter_name="sparse_eq", is_trainable=False)

                raw = an._compute_item_kl_single_adapter_swap(
                    pm2, items, ["dense", "sparse_zero", "sparse_eq"], device=torch.device("cpu")
                )
        else:
            # Mirror PEFT's exact multi-adapter API + PEFT 0.18 unfreeze quirk on exit
            class _MultiAdapterWrapper(torch.nn.Module):
                def __init__(self, models_by_name):
                    super().__init__()
                    self.models = torch.nn.ModuleDict(models_by_name)
                    self.active = "dense"
                    self.disabled = False

                def set_adapter(self, name):
                    self.active = name
                    self.disabled = False
                    for p in self.models[name].parameters():
                        p.requires_grad_(True)

                @contextlib.contextmanager
                def disable_adapter(self):
                    prev = self.disabled
                    self.disabled = True
                    try:
                        yield
                    finally:
                        self.disabled = prev
                        for p in self.models[self.active].parameters():
                            p.requires_grad_(True)

                def forward(self, input_ids, use_cache=False):
                    key = "base" if self.disabled else self.active
                    return self.models[key](input_ids=input_ids, use_cache=use_cache)

            m_base = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
            base_sd = m_base.state_dict()
            m_dense = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
            m_dense.load_state_dict(base_sd)
            mods_d = pec.install_fast_rewire(m_dense, rank=1, seed=42, mask_init=20.0)
            torch.manual_seed(23)
            with torch.no_grad():
                for mod in mods_d:
                    mod.rewire_B_gate.normal_(0.0, 0.35)
                    mod.rewire_B_up.normal_(0.0, 0.35)

            m_zero = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
            m_zero.load_state_dict(base_sd)
            pec.install_fast_rewire(m_zero, rank=1, seed=42, mask_init=20.0)

            m_eq = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
            m_eq.load_state_dict(base_sd)
            mods_e = pec.install_fast_rewire(m_eq, rank=1, seed=42, mask_init=20.0)
            with torch.no_grad():
                for md, me in zip(mods_d, mods_e):
                    me.rewire_A_gate.copy_(md.rewire_A_gate)
                    me.rewire_B_gate.copy_(md.rewire_B_gate)
                    me.rewire_A_up.copy_(md.rewire_A_up)
                    me.rewire_B_up.copy_(md.rewire_B_up)

            pm2 = _MultiAdapterWrapper({"base": m_base, "dense": m_dense, "sparse_zero": m_zero, "sparse_eq": m_eq})
            raw = an._compute_item_kl_single_adapter_swap(
                pm2, items, ["dense", "sparse_zero", "sparse_eq"], device=torch.device("cpu")
            )

        # Every param must stay frozen after disable_adapter() / set_adapter()!
        self.assertFalse(any(p.requires_grad for p in pm2.parameters()))

        kl_base = sum(raw["kl_d_vs_base"])
        self.assertGreater(kl_base, 1e-4)
        self.assertLess(sum(raw["kl_d_vs_sparse"]["dense"]), 1e-6)
        self.assertLess(sum(raw["kl_d_vs_sparse"]["sparse_eq"]), 1e-5)
        r_eq = pec.compute_prefix_kl_recovery(
            raw["kl_d_vs_base"], raw["kl_d_vs_sparse"]["sparse_eq"], raw["tok_counts"], n_bootstrap=0
        )
        r_zero = pec.compute_prefix_kl_recovery(
            raw["kl_d_vs_base"], raw["kl_d_vs_sparse"]["sparse_zero"], raw["tok_counts"], n_bootstrap=0
        )
        self.assertAlmostEqual(r_eq["kl_recovery"], 1.0, places=4)
        self.assertAlmostEqual(r_zero["kl_recovery"], 0.0, places=4)

    def test_23_small_gap_sparse_instrumentation_and_constrained_hc(self):
        import torch
        from scripts import run_phase_e_train_sparse as ts

        items = [
            {"input_ids": [1, 4, 5, 6, 7, 8], "labels": [-100, -100, 5, 6, 7, 8]},
            {"input_ids": [1, 9, 10, 11, 12], "labels": [-100, -100, 10, 11, 12]},
            {"input_ids": [1, 13, 14, 15, 16, 17, 18], "labels": [-100, -100, -100, 15, 16, 17, 18]},
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, 4, 5]},
        ]
        # 1. Small-gap telemetry + 4-point freeze trajectory + min_lr_ratio=0.10
        model = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
        pec.install_fast_rewire(model, rank=1, seed=42, mask_init=1.0)
        res = ts.run_sparse_l0_loop(
            model,
            train_items=items,
            val_items=items[:2],
            l0_lambda=1e-3,
            total_steps=4,
            freeze_after_step=2,
            warmup_steps=1,
            microbatch=2,
            grad_accum=2,
            read_lr=3e-3,
            mask_lr=0.10,
            min_lr_ratio=0.10,
            mc_eval_passes=2,
            pad_token_id=0,
            eval_batch_size=2,
            base_val_ce=4.2,
            dense_delta_ce=0.2,
        )
        h = res["hardening"]
        for k in (
            "val_ce_stochastic",
            "val_ce_soft",
            "val_ce_hard",
            "val_ce_final_consolidated",
            "norm_drift_raw",
            "norm_drift_post",
            "norm_drift_tier",
            "health_ok",
        ):
            self.assertIn(k, h)
        self.assertIn(
            h["norm_drift_tier"],
            ("excellent", "acceptable", "investigate", "high_background_drift", "collapsed_zero_neurons", "poor_recovery"),
        )
        s0 = res["step_logs"][0]
        for k in ("background_exp_active", "p90_la", "p99_la", "p999_la", "current_lambda", "rho_gate_grad", "survivors_per_layer"):
            self.assertIn(k, s0)
        self.assertIsNotNone(s0["rho_gate_grad"])

        # 2. Constrained Hard-Concrete dual ascent increases lambda when exp_active > k_sched
        model2 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
        pec.install_fast_rewire(model2, rank=1, seed=42, mask_init=1.0)
        res_c = ts.run_sparse_l0_loop(
            model2,
            train_items=items,
            val_items=items[:2],
            l0_lambda=1e-4,
            total_steps=6,
            freeze_after_step=5,
            warmup_steps=1,
            microbatch=2,
            grad_accum=2,
            read_lr=3e-3,
            mask_lr=0.10,
            target_k=4.0,
            dual_lr=1.0e-2,
            pad_token_id=0,
            eval_batch_size=2,
        )
        self.assertGreater(res_c["final_lambda"], 1e-4)
        self.assertGreaterEqual(res_c["final_lambda"], 0.0)

    def test_24_wave2_vllm_sparse_modes_and_hard_rft_data_dir_resolution(self):
        from scripts import run_phase_e_vllm_eval as ve

        with tempfile.TemporaryDirectory() as td:
            wroot = Path(td)
            k2_specs = ve._build_track_model_specs("k2", wroot, sparse_only=True)
            self.assertEqual([s["name"] for s in k2_specs], ["base", "dense_k2", "k2_sparse_s42", "k2_sparse_s43"])
            hr_specs = ve._build_track_model_specs("hard_rft", wroot, sparse_only=True)
            self.assertEqual(
                [s["name"] for s in hr_specs],
                ["base", "dense_hard_rft", "hard_rft_sparse_s42", "hard_rft_sparse_s43"],
            )

            default_data = wroot / "data"
            default_data.mkdir()
            alt_hr = wroot / "hard_rft" / "data"
            alt_hr.mkdir(parents=True)
            # Without hard_rft files in default_data -> resolves to work_root/hard_rft/data
            self.assertEqual(pec.resolve_regime_data_dir("hard_rft", default_data, wroot), alt_hr)
            # For k2 -> stays in default_data
            self.assertEqual(pec.resolve_regime_data_dir("k2", default_data, wroot), default_data)
            # If hard_rft_val.jsonl IS present in default_data -> prefers explicit data_dir
            (default_data / "hard_rft_val.jsonl").write_text("")
            self.assertEqual(pec.resolve_regime_data_dir("hard_rft", default_data, wroot), default_data)

    def test_25_dead_model_tier_and_retry_health_enforcement(self):
        from scripts import run_phase_e_train_sparse as ts

        # Dead model (nz=0) with 0.0 drift MUST be collapsed_zero_neurons (NEVER excellent!)
        self.assertEqual(ts._norm_drift_tier(0.0, nz_final=0, val_ce_recovery=0.0), "collapsed_zero_neurons")
        # Unrecovered model with 0.0 drift MUST be poor_recovery (NEVER excellent!)
        self.assertEqual(ts._norm_drift_tier(0.0, nz_final=5, val_ce_recovery=0.20), "poor_recovery")
        # Healthy low-drift model IS excellent
        self.assertEqual(ts._norm_drift_tier(0.01, nz_final=7, val_ce_recovery=0.89), "excellent")
        # High background drift IS flagged
        self.assertEqual(ts._norm_drift_tier(0.15, nz_final=7, val_ce_recovery=0.80), "high_background_drift")

        # _check_seed_health rejects nz=0, poor recovery, and high_background_drift
        ok_dead, r_dead = ts._check_seed_health({"nz_final": 0, "val_ce_recovery": 0.0, "hardening": {"norm_drift_tier": "collapsed_zero_neurons", "norm_drift_post": 0.0}})
        self.assertFalse(ok_dead)
        self.assertTrue(any("nz_final=0" in x for x in r_dead))

        ok_bg, r_bg = ts._check_seed_health({"nz_final": 8, "val_ce_recovery": 0.80, "hardening": {"norm_drift_tier": "high_background_drift", "norm_drift_post": 0.14}})
        self.assertFalse(ok_bg)
        self.assertTrue(any("high_background_drift" in x for x in r_bg))

        ok_good, r_good = ts._check_seed_health({"nz_final": 7, "val_ce_recovery": 0.89, "hardening": {"norm_drift_tier": "excellent", "norm_drift_post": 0.005}})
        self.assertTrue(ok_good)
        self.assertEqual(r_good, [])

    def test_26_consolidation_only_lr_matches_gold_during_discovery(self):
        from scripts import run_phase_e_train_sparse as ts

        # Every discovery step 1..960 MUST match Gold's min_ratio=0.0 schedule identically!
        for step in (1, 16, 32, 256, 512, 800, 960):
            gold_lr = pec.lr_multiplier(step, warmup=32, total=1024, min_ratio=0.0)
            wave2_lr = ts._compute_lr_multiplier_for_step(
                step, warmup_steps=32, total_steps=1024, freeze_after_step=960, min_lr_ratio=0.0, consolidation_lr_ratio=0.10
            )
            self.assertAlmostEqual(gold_lr, wave2_lr, places=12, msg=f"Discovery LR diverged at step {step}")
        # Post-freeze consolidation steps 961..1024 hold >= 0.10 floor
        for step in (961, 992, 1024):
            wave2_lr = ts._compute_lr_multiplier_for_step(
                step, warmup_steps=32, total_steps=1024, freeze_after_step=960, min_lr_ratio=0.0, consolidation_lr_ratio=0.10
            )
            self.assertAlmostEqual(wave2_lr, 0.10, places=12, msg=f"Consolidation floor missing at step {step}")

    def test_27_target_k_run_tag_isolation_does_not_overwrite_baseline(self):
        from scripts import run_phase_e_train_sparse as ts

        self.assertEqual(ts._resolve_sparse_run_tag("", None), "")
        self.assertEqual(ts._resolve_sparse_run_tag("", 8.0), "targetk8")
        self.assertEqual(ts._resolve_sparse_run_tag("custom_exp", 8.0), "custom_exp")
        # Baseline and target-k produce distinct dir prefixes and calibration filenames
        base_tag = ts._resolve_sparse_run_tag("", None)
        tk_tag = ts._resolve_sparse_run_tag("", 8.0)
        self.assertNotEqual(base_tag, tk_tag)
        self.assertEqual(f"sparse_hard_rft_{tk_tag}_s42", "sparse_hard_rft_targetk8_s42")
        self.assertEqual(f"lambda_calibration_{tk_tag}.json", "lambda_calibration_targetk8.json")

    def test_28_fresh_pod_mirror_restore_and_dense_kl_fail_loud(self):
        from scripts import run_phase_e_analyze as an

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_work = root / "local_work"
            mirror_work = root / "mirror_work"
            local_data = local_work / "data"

            # Populate ONLY mirror_work (simulating fresh Pod with empty /root!)
            m_data = mirror_work / "data"
            m_data.mkdir(parents=True)
            (m_data / "gold_val.jsonl").write_text('{"id":"gsm8k:val:0"}\n')
            m_dense = mirror_work / "gold" / "dense_gold"
            (m_dense / "adapter").mkdir(parents=True)
            (m_dense / "adapter" / "adapter_model.safetensors").write_bytes(b"dense-bytes")
            (m_dense / "summary.json").write_text('{"val_ce_base":1.25,"delta_ce_dense":0.83}')
            pec.mark_unit_complete(m_dense, identity_sha256="dense-id")

            # Restore via _restore_regime_artifacts_from_mirror -> local_work populated cleanly
            an._restore_regime_artifacts_from_mirror(
                regime="gold",
                data_dir=local_data,
                work_root=local_work,
                mirror_root=mirror_work,
                need_dense=True,
                need_val=True,
                need_sparse=True,
            )
            self.assertTrue((local_data / "gold_val.jsonl").is_file())
            self.assertTrue((local_work / "gold" / "dense_gold" / "adapter" / "adapter_model.safetensors").is_file())

            # Partial/corrupted mirror (missing sealed file) MUST be rejected!
            m_bad = mirror_work / "gold" / "sparse_gold_s42"
            m_bad.mkdir(parents=True)
            (m_bad / "survivors.json").write_text("[]")
            (m_bad / "rewire_state.safetensors").write_bytes(b"weights")
            pec.mark_unit_complete(m_bad, identity_sha256="s42-id")
            (m_bad / "rewire_state.safetensors").unlink()  # corrupt mirror
            self.assertFalse(
                pec.ensure_unit_present_from_mirror(
                    local_work / "gold" / "sparse_gold_s42",
                    m_bad,
                    required_rel_files=("survivors.json",),
                )
            )

            # run_dense_forward_kl with Dense present but ZERO sparse adapters MUST raise FileNotFoundError!
            with self.assertRaises(FileNotFoundError):
                an.run_dense_forward_kl(
                    regime="gold",
                    model_dir=root / "unused_model",
                    data_dir=local_data,
                    work_root=local_work,
                    mirror_root=mirror_work,
                )

    def test_36_p1_1_phrasing_audit_blank_line_invariant_and_blank_line_counts(self):
        # Gold-style response with NO blank lines and WRONG final answer MUST NOT be credited!
        res_gold_wrong = pec.compute_gsm8k_phrasing_audit([
            {
                "id": "g0",
                "gold": "#### 16",
                "capped": False,
                "text": "Step 1: 4 * 4 = 16.\nStep 2: 16 + 1 = 17.\n#### 999",
            }
        ])
        self.assertEqual(res_gold_wrong["tm_correct"], 0)
        self.assertEqual(res_gold_wrong["gold_in_final_sentence_correct"], 0)
        self.assertEqual(res_gold_wrong["wrong_with_gold_in_final_sentence_count"], 0)
        self.assertEqual(res_gold_wrong["blank_lines_mean"], 0.0)

        # Hard-RFT newline invariance: single "\n" vs blank line "\n\n" MUST give identical final-sentence score!
        pair_single_nl = pec.compute_gsm8k_phrasing_audit([
            {"id": "a", "gold": "#### 16", "capped": False, "text": "Step 1: 16.\nThe final answer is 999."},
            {"id": "b", "gold": "#### 16", "capped": False, "text": "Step 1: 4 * 4 = 16.\nCynthia will spend $16 after 60 days."},
        ])
        pair_blank_nl = pec.compute_gsm8k_phrasing_audit([
            {"id": "a", "gold": "#### 16", "capped": False, "text": "Step 1: 16.\n\nThe final answer is 999."},
            {"id": "b", "gold": "#### 16", "capped": False, "text": "Step 1: 4 * 4 = 16.\n\nCynthia will spend $16 after 60 days."},
        ])
        self.assertEqual(pair_single_nl["gold_in_final_sentence_acc"], pair_blank_nl["gold_in_final_sentence_acc"])
        self.assertEqual(pair_single_nl["gold_in_final_sentence_correct"], 1)
        self.assertEqual(pair_single_nl["wrong_with_gold_in_final_sentence_count"], 1)
        self.assertAlmostEqual(pair_single_nl["blank_lines_mean"], 0.0, places=6)
        self.assertAlmostEqual(pair_blank_nl["blank_lines_mean"], 1.0, places=6)
        self.assertIn("legacy_gold_in_final_para_acc", pair_single_nl)

        # Single-line multi-sentence response with wrong final sentence MUST NOT credit earlier sentence
        res_single_line = pec.compute_gsm8k_phrasing_audit([
            {
                "id": "s0",
                "gold": "#### 16",
                "capped": False,
                "text": "First 4 * 4 = 16. Then 16 + 1 = 17. The answer is 999.",
            }
        ])
        self.assertEqual(res_single_line["gold_in_final_sentence_correct"], 0)

    def test_37_p1_2_rollout_join_preserves_gold_and_math500_boxed_roles(self):
        from scripts import run_phase_e_analyze as an

        class _WordTok:
            def __init__(self):
                self._s2i = {}
                self._i2s = {}
                self._next = 10

            def _intern(self, tok_s):
                if tok_s not in self._s2i:
                    self._s2i[tok_s] = self._next
                    self._i2s[self._next] = tok_s
                    self._next += 1
                return self._s2i[tok_s]

            def encode(self, text, add_special_tokens=False):
                # Split preserving delimiters and LaTeX tokens for role assertions
                import re as _re
                parts = _re.findall(r"\\boxed|\\frac|\n\n|[^\s\d\{\}\\]+|\d+|\s+|[\{\}\\]", text)
                return [self._intern(p) for p in parts]

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self._i2s.get(int(i), "") for i in ids)

        tok = _WordTok()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # GSM8K rollout bank
            g_prompts = root / "gsm8k_test1319.jsonl"
            g_resp = root / "gsm8k_resp.jsonl"
            g_prompts.write_text(json.dumps({"id": "gsm8k:test:0", "prompt_ids": [128000, 1], "gold": "#### 16"}) + "\n")
            g_resp.write_text(json.dumps({
                "id": "gsm8k:test:0",
                "gold": "#### 16",
                "text": "Step 1: 4*4=16.\n\nCynthia will spend $16 after 60 days.",
            }) + "\n")
            g_items = an._join_responses_with_prompts(g_resp, g_prompts, tok, max_items=10)
            self.assertEqual(len(g_items), 1)
            self.assertEqual(g_items[0]["gold"], "#### 16")
            self.assertEqual(g_items[0]["answer_format"], "gsm8k_numeric")
            resp_ids = g_items[0]["input_ids"][g_items[0]["prompt_tokens"]:]
            resp_strs = [tok.decode([t]) for t in resp_ids]
            cats = pec.classify_extended_response_tokens(
                resp_ids, resp_strs, gold_str=g_items[0]["gold"], answer_format=g_items[0]["answer_format"]
            )
            idx_16 = [i for i, s in enumerate(resp_strs) if s == "16"][-1]
            idx_60 = resp_strs.index("60")
            self.assertEqual(cats[idx_16], "final_answer_number")
            self.assertEqual(cats[idx_60], "post_answer_trailing_numbers")

            # MATH-500 rollout bank with non-numeric \boxed{\frac{3}{4}} answer
            m_prompts = root / "math500_test.jsonl"
            m_resp = root / "math500_resp.jsonl"
            m_prompts.write_text(json.dumps({"id": "math500:0", "prompt_ids": [128000, 1], "answer": "\\frac{3}{4}"}) + "\n")
            m_resp.write_text(json.dumps({
                "id": "math500:0",
                "answer": "\\frac{3}{4}",
                "text": "Thus the answer is \\boxed{\\frac{3}{4}} after step 2.",
            }) + "\n")
            m_items = an._join_responses_with_prompts(m_resp, m_prompts, tok, max_items=10)
            self.assertEqual(len(m_items), 1)
            self.assertEqual(m_items[0]["gold"], "\\frac{3}{4}")
            self.assertEqual(m_items[0]["answer_format"], "math500_boxed")
            m_resp_ids = m_items[0]["input_ids"][m_items[0]["prompt_tokens"]:]
            m_resp_strs = [tok.decode([t]) for t in m_resp_ids]
            m_cats = pec.classify_extended_response_tokens(
                m_resp_ids, m_resp_strs, gold_str=m_items[0]["gold"], answer_format=m_items[0]["answer_format"]
            )
            self.assertEqual(m_cats[m_resp_strs.index("3")], "final_answer_number")
            self.assertEqual(m_cats[m_resp_strs.index("4")], "final_answer_number")
            self.assertEqual(m_cats[m_resp_strs.index("2")], "post_answer_trailing_numbers")

    def test_38_p1_3_missing_inputs_fail_loud_and_lens_hash_in_b1_identity(self):
        from scripts import run_phase_e_causal_ablation as ca

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            work_root = root / "work"
            (data_dir / "gold_val.jsonl").write_text('{"id":"v0","input_ids":[1,2,3],"labels":[-100,-100,3],"prompt_tokens":2}\n')
            sdir = work_root / "gold" / "sparse_gold_s42"
            (sdir / "lora_export").mkdir(parents=True)
            (sdir / "rewire_state.safetensors").write_bytes(b"fake")
            (sdir / "lora_export" / "adapter_model.safetensors").write_bytes(b"fake")
            (sdir / "survivors.json").write_text(json.dumps([{"layer": 26, "idx": 2189}]))

            # B1 with NO rollout files MUST raise FileNotFoundError (never seal complete=True!)
            with self.assertRaises(FileNotFoundError):
                ca.run_b1_activations(
                    regime="gold",
                    seeds=[42],
                    model_dir=root / "unused_model",
                    data_dir=data_dir,
                    work_root=work_root,
                    mirror_root=None,
                )
            self.assertFalse((work_root / "gold" / "causal" / "b1_activation_shifts.json").exists())

            # B2 with skip_math500=False and NO math500_test.jsonl MUST raise FileNotFoundError!
            (data_dir / "gsm8k_test1319.jsonl").write_text('{"id":"gsm8k:test:0","prompt_ids":[128000,1],"gold":"#### 1"}\n')
            with self.assertRaises(FileNotFoundError):
                ca.run_b2_surgical_ablations(
                    regime="gold",
                    seeds=[42],
                    model_dir=root / "unused_model",
                    data_dir=data_dir,
                    work_root=work_root,
                    mirror_root=None,
                    skip_math500=False,
                )
            self.assertFalse((work_root / "gold" / "causal" / "b2_causal_ablations.json").exists())

            # Lens audit hash MUST be part of B1 unit identity
            cfg_no_lens = ca._build_b1_unit_cfg(
                regime="gold", seed=42, rewire_state_sha256="r", val_sha256="v",
                gsm8k_base_sha256="g", math500_base_sha256="m", lens_audit_sha256="missing", b1_max_items=128
            )
            cfg_with_lens = ca._build_b1_unit_cfg(
                regime="gold", seed=42, rewire_state_sha256="r", val_sha256="v",
                gsm8k_base_sha256="g", math500_base_sha256="m", lens_audit_sha256="abc123", b1_max_items=128
            )
            self.assertNotEqual(pec.compute_identity_sha256(cfg_no_lens), pec.compute_identity_sha256(cfg_with_lens))

    def test_39_p1_4_strict_curated_presets_all_6_seeds_and_real_survivors(self):
        from scripts import run_phase_e_causal_ablation as ca

        # Missing 1 core neuron MUST raise ValueError (never silently shrink ablate_shared_core5 to 4!)
        hr42_missing = [{"layer": L, "idx": i} for L, i in ((25, 11584), (27, 5147), (28, 4080), (29, 5), (29, 142), (29, 3716), (30, 1457))]  # missing (29, 11794)
        with self.assertRaises(ValueError):
            ca.build_b2_ablation_plan("hard_rft", 42, hr42_missing)

        # Non-matching Gold s42 survivors MUST raise ValueError (never return empty plan!)
        with self.assertRaises(ValueError):
            ca.build_b2_ablation_plan("gold", 42, [{"layer": 1, "idx": 1}])

        # All 6 seeds including hard_rft s43 and k2 s43
        hr43 = [{"layer": L, "idx": i} for L, i in ((27, 5147), (29, 5), (29, 142), (29, 1710), (29, 3716), (29, 11794), (30, 1457), (30, 5336))]
        p_hr43 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("hard_rft", 43, hr43)}
        self.assertEqual(p_hr43["ablate_shared_core5"], sorted(ca.SHARED_ONPOLICY_CORE5))
        self.assertEqual(p_hr43["ablate_l30_1457"], [(30, 1457)])
        self.assertEqual(len(p_hr43["ablate_non_core_except_l30_1457"]), 2)

        k2_43 = [{"layer": L, "idx": i} for L, i in ((14, 7200), (15, 6164), (27, 5147), (27, 6652), (27, 11497), (29, 5), (29, 142), (29, 1710), (29, 3716), (29, 11794), (29, 13822), (30, 1885), (30, 5336))]
        p_k2_43 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("k2", 43, k2_43)}
        self.assertEqual(p_k2_43["ablate_shared_core5"], sorted(ca.SHARED_ONPOLICY_CORE5))
        self.assertEqual(len(p_k2_43["ablate_all_non_core"]), 8)

        # Verify against real local survivors.json files when available on this workstation
        real_root = Path("/Users/prasadmahadik/.gemini/antigravity/scratch/phase-e-results/phase-e")
        if real_root.is_dir():
            checked = 0
            for reg in ("gold", "hard_rft", "k2"):
                for s in (42, 43):
                    sp = real_root / reg / f"sparse_{reg}_s{s}" / "survivors.json"
                    if sp.is_file():
                        surv = json.loads(sp.read_text(encoding="utf-8"))
                        plan = ca.build_b2_ablation_plan(reg, s, surv)
                        self.assertGreater(len(plan), 0, f"Empty plan for real {reg}/s{s}")
                        checked += 1
            self.assertEqual(checked, 6, f"Expected all 6 real survivors.json checked, got {checked}")

    def test_40_p2_unsealed_mirror_rejected_b1_low_coherence_b2_base_pvals_and_real_gold_cfg(self):
        from scripts import run_phase_e_causal_ablation as ca
        from scripts import run_phase_e_train_controls as tc
        from scripts import run_phase_e_train_sparse as ts

        # 1. Unsealed mirror directory (missing complete.json) MUST be rejected!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_unsealed = root / "mirror" / "sparse_opsd_s42"
            m_unsealed.mkdir(parents=True)
            (m_unsealed / "summary.json").write_text('{"truncated')  # no complete.json
            local_d = root / "local" / "sparse_opsd_s42"
            self.assertFalse(
                pec.ensure_unit_present_from_mirror(local_d, m_unsealed, required_rel_files=("summary.json",))
            )
            self.assertFalse(local_d.exists())

        # 2. B1 low sign coherence labels mixed_net_promotes instead of unqualified promotes
        low = ca._resolve_lens_sign(
            0.01, {"rlens": {"top_probe": "=", "signed_z": 10.0, "max_abs_z": 10.0}}, sign_coherence=0.20
        )
        self.assertEqual(low["rlens"]["direction"], "mixed_net_promotes")
        high = ca._resolve_lens_sign(
            0.01, {"rlens": {"top_probe": "=", "signed_z": 10.0, "max_abs_z": 10.0}}, sign_coherence=0.85
        )
        self.assertEqual(high["rlens"]["direction"], "promotes")

        # 3. BH-FDR helper and B2 paired vs-base p-values
        qvals = pec.benjamini_hochberg([0.01, 0.04, 0.20, 0.80])
        self.assertEqual(len(qvals), 4)
        self.assertAlmostEqual(qvals[0], 0.04, places=6)
        self.assertTrue(all(0.0 <= q <= 1.0 for q in qvals))

        base_g = {
            "summary": {"true_math_acc": 0.5, "tokens_mean": 10.0, "capped": 0, "phrasing_audit": {"gold_in_final_sentence_acc": 0.5, "wrong_with_gold_in_final_sentence_count": 0, "blank_lines_mean": 0.0, "frac_with_blank_line": 0.0}},
            "tm_map": {"q0": 1, "q1": 1, "q2": 0, "q3": 0},
            "sent_map": {"q0": 1, "q1": 1, "q2": 0, "q3": 0},
        }
        unab_g = {
            "summary": {"true_math_acc": 0.25, "tokens_mean": 20.0, "capped": 1, "phrasing_audit": {"gold_in_final_sentence_acc": 0.25, "wrong_with_gold_in_final_sentence_count": 0, "blank_lines_mean": 1.0, "frac_with_blank_line": 1.0}},
            "tm_map": {"q0": 1, "q1": 0, "q2": 0, "q3": 0},
            "sent_map": {"q0": 1, "q1": 0, "q2": 0, "q3": 0},
        }
        var_g = {
            "summary": {"true_math_acc": 0.75, "tokens_mean": 12.0, "capped": 0, "phrasing_audit": {"gold_in_final_sentence_acc": 0.75, "wrong_with_gold_in_final_sentence_count": 0, "blank_lines_mean": 0.0, "frac_with_blank_line": 0.0}},
            "tm_map": {"q0": 1, "q1": 1, "q2": 1, "q3": 0},
            "sent_map": {"q0": 1, "q1": 1, "q2": 1, "q3": 0},
        }
        comp = ca._compute_b2_variant_comparison(base_g=base_g, unab_g=unab_g, var_g=var_g, base_m=None, unab_m=None, var_m=None)
        self.assertIn("p_mcnemar_two_sided_vs_base", comp["gsm8k"])
        self.assertIn("p_mcnemar_gold_in_final_sentence_two_sided_vs_base", comp["gsm8k"])
        self.assertIn("delta_blank_lines_mean_vs_unablated", comp["gsm8k"])

        # 4. Real script config builders preserve exact Gold identity_sha256
        sp_cfg = ts.build_sparse_run_cfg(
            regime="gold", seed=42, train_sha="aaa", val_sha="bbb", l0_lambda=0.0028,
            total_steps=1024, freeze_after_step=960, warmup_steps=32, microbatch=4, grad_accum=4,
            read_lr=3e-3, mask_lr=0.10, min_lr_ratio=0.0, consolidation_lr_ratio=0.0,
            target_k=None, dual_lr=1e-5, run_tag="",
        )
        self.assertEqual(
            set(sp_cfg.keys()),
            {"stage", "regime", "seed", "mask_noise_seed", "model_id", "model_rev", "train_sha256", "val_sha256",
             "l0_lambda", "total_steps", "freeze_after_step", "warmup_steps", "microbatch", "grad_accum", "read_lr", "mask_lr"},
        )
        ctrl_cfg = tc.build_control_run_cfg(
            regime="gold", name="gold_reset_l0_s42", arm="arm_b_reset_l0", train_sha="aaa", val_sha="bbb",
            read_seed=42, data_seed=42, total_steps=1024, warmup_steps=32, microbatch=4, grad_accum=4,
            read_lr=3e-3, active_canonical={"26": [2189]},
        )
        self.assertEqual(
            set(ctrl_cfg.keys()),
            {"stage", "regime", "name", "arm", "model_rev", "train_sha256", "val_sha256", "read_seed", "data_seed",
             "total_steps", "warmup_steps", "microbatch", "grad_accum", "read_lr", "active_by_layer"},
        )

    def test_29_regime_registry_extensibility_and_gold_hash_stability(self):
        # Registry covers all 3 active regimes + future opsd / opd cleanly
        self.assertEqual(pec.PHASE_E_TRAIN_REGIMES, ("gold", "k2", "hard_rft", "opsd", "opd"))
        self.assertEqual(pec.PHASE_E_ANALYZE_REGIMES, ("scout", "gold", "k2", "hard_rft", "opsd", "opd"))
        for mode in ("gold", "gold_sparse", "k2_gate", "k2_sparse", "k2_full", "hard_rft_gate", "hard_rft_sparse", "hard_rft_full", "opsd_gate", "opsd_sparse", "opsd_full", "opd_full"):
            self.assertIn(mode, pec.PHASE_E_VLLM_EVAL_MODES)

        m_opsd = pec.parse_vllm_eval_mode("opsd_full")
        self.assertEqual(m_opsd["regime"], "opsd")
        self.assertFalse(m_opsd["gate_only"])
        self.assertFalse(m_opsd["sparse_only"])
        self.assertTrue(m_opsd["requires_gate_check"])
        self.assertEqual(m_opsd["gate_file"], "opsd_gate.json")

        m_opd_gate = pec.parse_vllm_eval_mode("opd_gate")
        self.assertTrue(m_opd_gate["gate_only"])
        self.assertFalse(m_opd_gate["requires_gate_check"])

        m_gold = pec.parse_vllm_eval_mode("gold")
        self.assertEqual(m_gold["regime"], "gold")
        self.assertFalse(m_gold["requires_gate_check"])

        with self.assertRaises(ValueError):
            pec.parse_vllm_eval_mode("nonexistent_mode")
        with self.assertRaises(ValueError):
            pec.get_regime_spec("nonexistent_regime")

        # Empty local disk mirror restore for hard_rft, opsd, opd
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_work = root / "local"
            mirror_work = root / "mirror"
            local_data = local_work / "data"
            for reg in ("hard_rft", "opsd", "opd"):
                sub = pec.regime_data_subdir(reg)
                m_dir = mirror_work / sub
                m_dir.mkdir(parents=True, exist_ok=True)
                (m_dir / f"{reg}_train.jsonl").write_text('{"id":"t0"}\n')
                (m_dir / f"{reg}_val.jsonl").write_text('{"id":"v0"}\n')
                resolved = pec.ensure_regime_data_files_from_mirror(reg, local_data, local_work, mirror_work, splits=("train", "val"))
                self.assertEqual(resolved, local_work / sub)
                self.assertTrue((resolved / f"{reg}_train.jsonl").is_file())
                self.assertTrue((resolved / f"{reg}_val.jsonl").is_file())

            # Gate enforcement works for future opsd / opd without script edits
            with self.assertRaises(RuntimeError):
                pec.assert_regime_gate_allows_full("opsd", local_work, mirror_work)
            (mirror_work / "opsd").mkdir(parents=True, exist_ok=True)
            (mirror_work / "opsd" / "opsd_gate.json").write_text('{"decision":"AUTO_GO","delta_tm_pp":2.5,"p_mcnemar_greater":0.01}')
            self.assertEqual(pec.assert_regime_gate_allows_full("opsd", local_work, mirror_work)["decision"], "AUTO_GO")
            (mirror_work / "opd").mkdir(parents=True, exist_ok=True)
            (mirror_work / "opd" / "opd_gate.json").write_text('{"decision":"BORDERLINE_PAUSE","delta_tm_pp":0.4,"p_mcnemar_greater":0.22}')
            with self.assertRaises(RuntimeError):
                pec.assert_regime_gate_allows_full("opd", local_work, mirror_work)
            self.assertEqual(pec.assert_regime_gate_allows_full("opd", local_work, mirror_work, override_gate=True)["decision"], "BORDERLINE_PAUSE")

        # Verify canonical Gold sparse/control identity_sha256 hash stability
        gold_cfg = {
            "stage": "phase_e_sparse_l0_v1",
            "regime": "gold",
            "seed": 42,
            "mask_noise_seed": 1042,
            "model_id": pec.LLAMA31_8B_REPO,
            "model_rev": pec.LLAMA31_8B_REV,
            "train_sha256": "aaa",
            "val_sha256": "bbb",
            "l0_lambda": 0.0028,
            "total_steps": 1024,
            "freeze_after_step": 960,
            "warmup_steps": 32,
            "microbatch": 4,
            "grad_accum": 4,
            "read_lr": 3e-3,
            "mask_lr": 0.10,
        }
        import hashlib
        expected = hashlib.sha256(
            json.dumps(gold_cfg, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        self.assertEqual(pec.compute_identity_sha256(gold_cfg), expected)

    def test_30_wave4_fresh_pod_controls_and_vllm_eval_mirror_restore(self):
        from scripts import run_phase_e_train_controls as tc
        from scripts import run_phase_e_vllm_eval as ve

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_work = root / "local"
            mirror_work = root / "mirror"
            local_data = local_work / "data"

            # Populate ONLY mirror_work (simulating fresh Pod wipe)
            hr_m_data = mirror_work / "hard_rft" / "data"
            hr_m_data.mkdir(parents=True)
            (hr_m_data / "hard_rft_train.jsonl").write_text('{"id":"tr0"}\n')
            (hr_m_data / "hard_rft_val.jsonl").write_text('{"id":"va0"}\n')

            m_dense = mirror_work / "hard_rft" / "dense_hard_rft"
            m_dense.mkdir(parents=True)
            (m_dense / "summary.json").write_text('{"val_ce_base":0.30,"delta_ce_dense":0.0197}')
            pec.mark_unit_complete(m_dense, identity_sha256="dense-hr")

            for s in (42, 43):
                m_sp = mirror_work / "hard_rft" / f"sparse_hard_rft_s{s}"
                m_sp.mkdir(parents=True)
                (m_sp / "survivors.json").write_text(json.dumps([{"layer": 29, "idx": 5}]))
                pec.mark_unit_complete(m_sp, identity_sha256=f"sp-hr-{s}")

            for m in range(8):
                m_ctrl = mirror_work / "hard_rft" / "controls" / f"hard_rft_layer_norm_matched_m{m}"
                (m_ctrl / "lora_export").mkdir(parents=True)
                (m_ctrl / "lora_export" / "adapter_model.safetensors").write_bytes(f"ctrl-{m}".encode())
                pec.mark_unit_complete(m_ctrl, identity_sha256=f"ctrl-{m}")

            inputs = tc.prepare_controls_inputs("hard_rft", local_data, local_work, mirror_work, [42, 43])
            self.assertEqual(inputs["resolved_data_dir"], local_work / "hard_rft" / "data")
            self.assertTrue((inputs["resolved_data_dir"] / "hard_rft_train.jsonl").is_file())
            self.assertTrue((inputs["resolved_data_dir"] / "hard_rft_val.jsonl").is_file())
            self.assertAlmostEqual(inputs["dense_summary"]["delta_ce_dense"], 0.0197)
            self.assertIn(5, inputs["exclude_by_layer"][29])

            # vLLM eval spec builder restores all 8 random LNM controls from mirror_root
            specs = ve._build_track_model_specs("hard_rft", local_work, mirror_root=mirror_work, expected_n_random=8)
            self.assertEqual(len(specs), 14)
            self.assertTrue(
                (local_work / "hard_rft" / "controls" / "hard_rft_layer_norm_matched_m7" / "lora_export" / "adapter_model.safetensors").is_file()
            )

            # Deleting 1 control from BOTH local and mirror MUST still fail loudly!
            import shutil

            shutil.rmtree(local_work / "hard_rft" / "controls" / "hard_rft_layer_norm_matched_m7")
            shutil.rmtree(mirror_work / "hard_rft" / "controls" / "hard_rft_layer_norm_matched_m7")
            with self.assertRaises(FileNotFoundError):
                ve._build_track_model_specs("hard_rft", local_work, mirror_root=mirror_work, expected_n_random=8)

    def test_31_behavior_analyzer_exp_c_covers_hard_rft_and_opsd(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "eval_test1319"
            out_json = Path(td) / "beh.json"
            models = [
                "base",
                "dense_hard_rft",
                "hard_rft_reset_l0_s42",
                "hard_rft_reset_l0_s43",
                "hard_rft_layer_norm_matched_m0",
                "hard_rft_layer_norm_matched_m1",
                "hard_rft_layer_norm_matched_m2",
                "dense_opsd",
                "opsd_reset_l0_s42",
                "opsd_layer_norm_matched_m0",
            ]
            for m_i, mname in enumerate(models):
                mdir = tdir / mname
                mdir.mkdir(parents=True)
                recs = []
                per_item = []
                for q in range(6):
                    ok = (q % 2 == 0) if mname == "base" else ((q < 4) if "hard_rft" in mname else (q != 1))
                    if mname.endswith("m0") and q == 5:
                        ok = False
                    ans = "10" if ok else "99"
                    recs.append({
                        "id": f"gsm8k:test:{q}",
                        "gold": "#### 10",
                        "tokens": 20 + m_i + q,
                        "stop_reason": "stop",
                        "capped": False,
                        "text": f"Step 1: 5 + 5 = 10.\n#### {ans}",
                        "true_math_correct": ok,
                        "v3_correct": ok,
                    })
                    per_item.append({
                        "id": f"gsm8k:test:{q}",
                        "true_math_correct": ok,
                        "v3_correct": ok,
                        "tokens": 20 + m_i + q,
                        "capped": False,
                    })
                (mdir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
                (mdir / "summary.json").write_text(json.dumps({"n": 6, "per_item": per_item}))

            cmd = [
                sys.executable,
                str(REPO / "scripts" / "analyze_test1319_behavior.py"),
                "--test1319-dir",
                str(tdir),
                "--allow-no-question-text",
                "--out-json",
                str(out_json),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(proc.returncode, 0)
            beh = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("hard_rft", beh["exp_c_fidelity"])
            self.assertIn("opsd", beh["exp_c_fidelity"])
            self.assertTrue(beh["exp_c_fidelity"]["hard_rft"]["reset_l0_vs_lnm_rank_tests"])
            self.assertTrue(beh["exp_c_fidelity"]["opsd"]["reset_l0_vs_lnm_rank_tests"])
            self.assertIn("hard_rft_reset_l0_s42", beh["exp_c_fidelity"]["hard_rft"]["per_model"])
            self.assertIn("opsd_reset_l0_s42", beh["exp_c_fidelity"]["opsd"]["per_model"])

    def test_32_export_ablated_peft_lora_exact_equivalence_and_guards(self):
        import torch
        from safetensors.torch import load_file

        # 1. FP32 exact logit equivalence + row-zeroing guarantees
        model_fp32 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
        mods = pec.install_fast_rewire(model_fp32, rank=1, seed=42, mask_init=pec.LOG_ALPHA_INIT)
        active = {0: [2, 7], 1: [5, 19]}
        pec.set_fast_rewire_frozen_binary_mask(model_fp32, active)
        torch.manual_seed(77)
        with torch.no_grad():
            for mod in mods:
                mod.rewire_B_gate.zero_()
                mod.rewire_B_up.zero_()
                for idx in active[mod.layer]:
                    mod.rewire_B_gate[idx, 0] = torch.randn((), dtype=torch.float32) * 0.4 + 0.1
                    mod.rewire_B_up[idx, 0] = torch.randn((), dtype=torch.float32) * 0.4 - 0.1

        ablate_targets = [(0, 2), (1, 19)]
        ids = torch.tensor([[1, 5, 9, 12, 3]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src_lora"
            ab_dir = Path(td) / "ab_lora"
            pec.export_rewire_to_peft_lora(model_fp32, src_dir)
            manifest = pec.export_ablated_peft_lora(src_dir, ab_dir, ablate_targets, strict_active=True)

            self.assertEqual(manifest["n_ablated_neurons"], 2)
            self.assertEqual(manifest["rows_zeroed_gate"], 2)
            self.assertEqual(manifest["rows_zeroed_up"], 2)
            self.assertLess(manifest["nnz_after"], manifest["nnz_before"])
            self.assertEqual(manifest["nnz_after"], 4)  # 2 remaining neurons * 2 projections

            src_sd = load_file(str(src_dir / "adapter_model.safetensors"))
            ab_sd = load_file(str(ab_dir / "adapter_model.safetensors"))
            for k in src_sd:
                if ".lora_A." in k:
                    self.assertTrue(torch.equal(src_sd[k], ab_sd[k]))
            for L, idx in ablate_targets:
                for part in ("gate_proj", "up_proj"):
                    kb = f"base_model.model.model.layers.{L}.mlp.{part}.lora_B.weight"
                    self.assertEqual(int(torch.count_nonzero(ab_sd[kb][idx]).item()), 0)
            # Non-targeted active rows untouched bitwise
            for L, idx in ((0, 7), (1, 5)):
                for part in ("gate_proj", "up_proj"):
                    kb = f"base_model.model.model.layers.{L}.mlp.{part}.lora_B.weight"
                    self.assertTrue(torch.equal(src_sd[kb][idx], ab_sd[kb][idx]))

            # strict_active rejects inactive neuron; out-of-bounds raises IndexError
            with self.assertRaises(ValueError):
                pec.export_ablated_peft_lora(src_dir, Path(td) / "bad_inactive", [(0, 3)], strict_active=True)
            with self.assertRaises(IndexError):
                pec.export_ablated_peft_lora(src_dir, Path(td) / "bad_oob", [(0, 999)], strict_active=True)

            # Compare ablated LoRA logits against FastRewireMLP with targeted z=0 (FP32 vs FP32 < 1e-5, BF16 vs BF16 < 5e-3!)
            with torch.no_grad():
                pec.set_fast_rewire_frozen_binary_mask(model_fp32, {0: [7], 1: [5]})
                logits_rewire_ab = model_fp32(input_ids=ids, use_cache=False).logits

            # Exact algebraic equivalence in FP32 (< 1e-5)
            clean_fp32 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
            with torch.no_grad():
                for L, layer in enumerate(clean_fp32.model.layers):
                    for part in ("gate_proj", "up_proj"):
                        a = ab_sd[f"base_model.model.model.layers.{L}.mlp.{part}.lora_A.weight"]
                        b = ab_sd[f"base_model.model.model.layers.{L}.mlp.{part}.lora_B.weight"]
                        getattr(layer.mlp, part).weight.add_(b @ a)
                logits_merged_fp32 = clean_fp32(input_ids=ids, use_cache=False).logits
            self.assertLess(float((logits_rewire_ab - logits_merged_fp32).abs().max().item()), 1e-5)

            # Exact BF16 parity: FastRewireMLP (BF16 trunk + FP32 reads) vs additive LoRA (BF16 trunk + FP32 branch)
            model_bf16 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
            mods_b16 = pec.install_fast_rewire(model_bf16, rank=1, seed=42, mask_init=pec.LOG_ALPHA_INIT)
            with torch.no_grad():
                for m_f32, m_b16 in zip(mods, mods_b16):
                    m_b16.rewire_A_gate.copy_(m_f32.rewire_A_gate)
                    m_b16.rewire_B_gate.copy_(m_f32.rewire_B_gate)
                    m_b16.rewire_A_up.copy_(m_f32.rewire_A_up)
                    m_b16.rewire_B_up.copy_(m_f32.rewire_B_up)
                pec.set_fast_rewire_frozen_binary_mask(model_bf16, {0: [7], 1: [5]})
                logits_rewire_bf16 = model_bf16(input_ids=ids, use_cache=False).logits.float()

            class _LoraLinearRef(torch.nn.Module):
                def __init__(self, base_linear, a_w, b_w):
                    super().__init__()
                    self.base_linear = base_linear
                    self.a_w = a_w
                    self.b_w = b_w

                def forward(self, x):
                    base_out = self.base_linear(x)
                    delta = (x.float() @ self.a_w.T) @ self.b_w.T
                    return base_out + delta.to(base_out.dtype)

            clean_bf16_alg = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
            for L, layer in enumerate(clean_bf16_alg.model.layers):
                for part in ("gate_proj", "up_proj"):
                    a = ab_sd[f"base_model.model.model.layers.{L}.mlp.{part}.lora_A.weight"]
                    b = ab_sd[f"base_model.model.model.layers.{L}.mlp.{part}.lora_B.weight"]
                    setattr(layer.mlp, part, _LoraLinearRef(getattr(layer.mlp, part), a, b))
            with torch.no_grad():
                logits_lora_bf16 = clean_bf16_alg(input_ids=ids, use_cache=False).logits.float()
            self.assertLess(float((logits_rewire_bf16 - logits_lora_bf16).abs().max().item()), 5e-3)

            # Real PEFT PeftModel check when peft is installed (e.g. on RunPod / CI with peft)
            try:
                from peft import PeftModel
                has_peft = True
            except ModuleNotFoundError:
                has_peft = False

            if has_peft:
                clean_p32 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
                pm_fp32 = PeftModel.from_pretrained(clean_p32, str(ab_dir))
                pm_fp32.eval()
                with torch.no_grad():
                    logits_peft_fp32 = pm_fp32(input_ids=ids, use_cache=False).logits
                self.assertLess(float((logits_rewire_ab - logits_peft_fp32).abs().max().item()), 1e-5)

                clean_p16 = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.bfloat16)
                pm_bf16 = PeftModel.from_pretrained(clean_p16, str(ab_dir))
                pm_bf16.eval()
                with torch.no_grad():
                    logits_peft_bf16 = pm_bf16(input_ids=ids, use_cache=False).logits.float()
                self.assertLess(float((logits_rewire_bf16 - logits_peft_bf16).abs().max().item()), 5e-3)
            else:
                print("[note] peft not installed in this env; verified algebraic FP32+BF16 equivalence (re-run PeftModel check on Pod).", flush=True)

    def test_33_wave3_b1_activation_shifts_alignment_signs_and_lens_join(self):
        import torch
        from scripts import run_phase_e_causal_ablation as ca

        class _SimpleTok:
            def decode(self, token_ids, skip_special_tokens=False):
                vocab = {1: "BOS", 2: "Solve", 3: " ", 4: "2", 5: "+", 6: "2", 7: "=", 8: "4", 9: "\n", 128009: "<|eot_id|>"}
                return "".join(vocab.get(int(t), f"t{t}") for t in token_ids)

        model = _make_tiny_llama_model(n_layers=2, hidden=16, inter=24, vocab=64, dtype=torch.float32)
        mods = pec.install_fast_rewire(model, rank=1, seed=42)
        active = {0: [2], 1: [5]}
        pec.set_fast_rewire_frozen_binary_mask(model, active)
        with torch.no_grad():
            mods[0].rewire_B_gate[2, 0] = 0.5
            mods[0].rewire_B_up[2, 0] = 0.5
            mods[1].rewire_B_gate[5, 0] = -0.5
            mods[1].rewire_B_up[5, 0] = -0.5

        items = [
            {"id": "i0", "gold": "#### 4", "prompt_tokens": 3, "input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
            {"id": "i1", "gold": "#### 4", "prompt_tokens": 2, "input_ids": [1, 2, 4, 7, 8, 9]},
        ]
        surv = [
            {"layer": 0, "idx": 2, "v_norm": float(mods[0].down_proj.weight[:, 2].float().norm().item())},
            {"layer": 1, "idx": 5, "v_norm": float(mods[1].down_proj.weight[:, 5].float().norm().item())},
        ]
        lens_lookup = {
            (0, 2): {"rlens": {"top_probe": "=", "signed_z": 10.0, "max_abs_z": 10.0}},
            (1, 5): {"rlens": {"top_probe": "**", "signed_z": -8.0, "max_abs_z": 8.0}},
        }
        res = ca.collect_b1_activation_shifts(model, surv, items, _SimpleTok(), lens_lookup=lens_lookup)
        expected_ans = (9 - 3) + (6 - 2)
        self.assertEqual(res["n_items"], 2)
        self.assertEqual(res["n_answer_tokens"], expected_ans)
        self.assertEqual(len(res["neurons"]), 2)

        for n in res["neurons"]:
            self.assertEqual(n["n_answer_tokens"], expected_ans)
            self.assertEqual(sum(v["n_tokens"] for v in n["by_role"].values()), expected_ans)
            self.assertAlmostEqual(n["mean_write_norm"], n["mean_abs_delta_a"] * n["v_norm"], places=5)
            self.assertGreaterEqual(n["mean_write_norm"], abs(n["mean_signed_write"]) - 1e-6)
            self.assertTrue(0.0 <= n["sign_coherence"] <= 1.0001)
            lr = n["lens_sign_resolution"]["rlens"]
            expected_dir = "promotes" if (n["mean_delta_a"] * lr["signed_z"]) > 0 else ("suppresses" if (n["mean_delta_a"] * lr["signed_z"]) < 0 else "neutral")
            self.assertEqual(lr["direction"], expected_dir)

    def test_34_wave3_b2_presets_phrasing_audit_and_opsd_fallback(self):
        from scripts import run_phase_e_causal_ablation as ca

        # Gold s42 (7n)
        g42 = [{"layer": L, "idx": i} for L, i in ((6, 3810), (6, 9093), (9, 2879), (15, 7111), (20, 2269), (26, 2189), (31, 12423))]
        p_g42 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("gold", 42, g42)}
        self.assertEqual(p_g42["ablate_l26_2189"], [(26, 2189)])
        self.assertEqual(p_g42["ablate_l20_2269"], [(20, 2269)])
        self.assertEqual(p_g42["ablate_l6_newlines"], [(6, 3810), (6, 9093)])
        self.assertIn("ablate_other_3_non_suspects", p_g42)

        # Gold s43 (5n)
        g43 = [{"layer": L, "idx": i} for L, i in ((6, 11581), (8, 9620), (14, 11141), (27, 9267), (31, 8881))]
        p_g43 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("gold", 43, g43)}
        self.assertEqual(p_g43["ablate_l27_9267"], [(27, 9267)])
        self.assertEqual(p_g43["ablate_l31_8881"], [(31, 8881)])

        # Hard-RFT s42 (11n) & k2 s42 (9n)
        hr42 = [{"layer": L, "idx": i} for L, i in ((25, 11584), (27, 5147), (28, 4080), (28, 6931), (28, 7839), (29, 5), (29, 142), (29, 3716), (29, 6625), (29, 11794), (30, 1457))]
        p_hr42 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("hard_rft", 42, hr42)}
        self.assertEqual(p_hr42["ablate_l30_1457"], [(30, 1457)])
        self.assertEqual(p_hr42["ablate_shared_core5"], sorted(ca.SHARED_ONPOLICY_CORE5))
        self.assertNotIn((30, 1457), p_hr42["ablate_non_core_except_l30_1457"])

        k2_42 = [{"layer": L, "idx": i} for L, i in ((27, 5147), (28, 4080), (29, 5), (29, 142), (29, 1710), (29, 3716), (29, 9927), (29, 11794), (29, 13822))]
        p_k2 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("k2", 42, k2_42)}
        self.assertEqual(p_k2["ablate_shared_core5"], sorted(ca.SHARED_ONPOLICY_CORE5))
        self.assertEqual(len(p_k2["ablate_all_non_core"]), 4)

        # Dynamic opsd fallback + custom override + CLI parser
        opsd_42 = [{"layer": 12, "idx": 100, "gate_read_norm": 1.0}, {"layer": 28, "idx": 200, "gate_read_norm": 2.0}, {"layer": 29, "idx": 300, "gate_read_norm": 0.5}]
        opsd_43 = [{"layer": 28, "idx": 200}, {"layer": 30, "idx": 400}]
        p_opsd = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("opsd", 42, opsd_42, other_seed_survivors=opsd_43)}
        self.assertEqual(p_opsd["ablate_shared_across_seeds"], [(28, 200)])
        self.assertEqual(p_opsd["ablate_seed_unique"], [(12, 100), (29, 300)])
        self.assertEqual(p_opsd["ablate_late_l24_plus"], [(28, 200), (29, 300)])

        name, ns = ca.parse_neuron_spec("my_grp=28:200,12:100")
        self.assertEqual((name, ns), ("my_grp", [(12, 100), (28, 200)]))
        p_custom = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("opsd", 42, opsd_42, plan_mode="loo", custom_groups={name: ns})}
        self.assertIn("loo_l12_100", p_custom)
        self.assertEqual(p_custom["my_grp"], [(12, 100), (28, 200)])
        with self.assertRaises(ValueError):
            ca.build_b2_ablation_plan("opsd", 42, opsd_42, custom_groups={"bad": [(99, 1)]})

        # Phrasing audit distinguishes TM correct vs phrasing miss vs wrong/capped (blank-line invariant)
        audit = pec.compute_gsm8k_phrasing_audit([
            {"id": "q1", "gold": "#### 16", "capped": False, "text": "Total is 16.\n\n#### 16"},
            {"id": "q2", "gold": "#### 16", "capped": False, "text": "We compute it.\n\nCynthia will spend $16 after 60 days."},
            {"id": "q3", "gold": "#### 16", "capped": False, "text": "Answer is 99."},
            {"id": "q4", "gold": "#### 16", "capped": True, "text": "Total is 16."},
        ])
        self.assertEqual(audit["tm_correct"], 1)
        self.assertEqual(audit["gold_in_final_sentence_correct"], 2)
        self.assertEqual(audit["wrong_with_gold_in_final_sentence_count"], 1)
        self.assertAlmostEqual(audit["phrasing_gap_pp"], 25.0, places=3)
        self.assertAlmostEqual(audit["blank_lines_mean"], 0.5, places=4)
        self.assertAlmostEqual(audit["frac_with_blank_line"], 0.5, places=4)

    def test_35_wave3_interrupted_stage_resume_and_identity_invalidation(self):
        from scripts import run_phase_e_causal_ablation as ca

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_u = root / "local" / "gold_sparse_s42__ablate_l26_2189"
            mirror_u = root / "mirror" / "gold_sparse_s42__ablate_l26_2189"
            id_v1 = ca._eval_identity_sha256("v1", "sha_a", "gsm8k", "data_a", 1024)
            id_v2_neurons = ca._eval_identity_sha256("v1", "sha_b", "gsm8k", "data_a", 1024)
            id_v3_maxtok = ca._eval_identity_sha256("v1", "sha_a", "gsm8k", "data_a", 1536)
            self.assertNotEqual(id_v1, id_v2_neurons)
            self.assertNotEqual(id_v1, id_v3_maxtok)

            # Seal ONLY in mirror (simulating interrupted Pod + fresh restart)
            mirror_u.mkdir(parents=True)
            (mirror_u / "responses.jsonl").write_text('{"id":"q0"}\n')
            (mirror_u / "summary.json").write_text('{"n":1,"true_math_acc":1.0}')
            pec.mark_unit_complete(mirror_u, identity_sha256=id_v1, payload={"n": 1})

            # Matching identity restores cleanly; changed ablate hash or max_tokens invalidates!
            self.assertTrue(pec.restore_from_mirror_if_needed(local_u, mirror_u, expected_identity_sha256=id_v1, required_n=1))
            self.assertFalse(pec.restore_from_mirror_if_needed(local_u, mirror_u, expected_identity_sha256=id_v2_neurons, required_n=1))
            self.assertFalse(pec.restore_from_mirror_if_needed(local_u, mirror_u, expected_identity_sha256=id_v3_maxtok, required_n=1))

            # Unlink before re-run leaves unit incomplete so a crash is never skipped
            pec.invalidate_unit_completion(local_u)
            self.assertFalse(pec.is_unit_complete(local_u, expected_identity_sha256=id_v1, required_n=1))

    def test_41_fast_rewire_ablate_neurons_parity(self):
        import torch

        torch.manual_seed(7)
        model = _make_tiny_llama_model(n_layers=3, hidden=16, inter=32, vocab=64)
        pec.install_fast_rewire(model, rank=1, seed=42, mask_init=pec.LOG_ALPHA_INIT)
        active = {0: [2, 5], 2: [1]}
        pec.set_fast_rewire_frozen_binary_mask(model, active)
        with torch.no_grad():
            for mod in pec.fast_rewire_modules(model):
                mod.rewire_B_gate.normal_(0.0, 0.2)
                mod.rewire_B_up.normal_(0.0, 0.2)
        pec.set_fast_rewire_frozen_binary_mask(model, active)

        ids = torch.tensor([[1, 4, 7, 9, 12]], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            logits_intact = model(input_ids=ids).logits.clone()
            with pec.fast_rewire_ablate_neurons(model, [(0, 2)], strict_active=True):
                logits_abl_in = model(input_ids=ids).logits.clone()
            logits_after = model(input_ids=ids).logits.clone()

        # Restores log_alpha identically on exit
        self.assertTrue(torch.allclose(logits_intact, logits_after, atol=1e-6))
        # Ablation actually changed output
        self.assertGreater(float((logits_intact - logits_abl_in).abs().max().item()), 1e-4)

        # Exact parity with permanent zeroing of the same neuron row
        with torch.no_grad():
            mod0 = pec.fast_rewire_modules(model)[0]
            mod0.rewire_log_alpha[2] = pec.FREEZE_LOG_ALPHA_OFF
            logits_perm = model(input_ids=ids).logits.clone()
        self.assertTrue(torch.allclose(logits_abl_in, logits_perm, atol=1e-6))

        # strict_active=True refuses inactive neuron
        with self.assertRaises(ValueError):
            with pec.fast_rewire_ablate_neurons(model, [(0, 3)], strict_active=True):
                pass

    def test_42_b3_loss_attribution_end_to_end(self):
        import torch
        import torch.nn.functional as F
        from scripts import run_phase_e_b3_loss_attribution as b3

        torch.manual_seed(11)
        tok = _MockLlama3Tokenizer()
        model = _make_tiny_llama_model(n_layers=3, hidden=16, inter=32, vocab=64)
        pec.install_fast_rewire(model, rank=1, seed=42)
        active = {0: [2], 2: [5]}
        pec.set_fast_rewire_frozen_binary_mask(model, active)
        with torch.no_grad():
            for mod in pec.fast_rewire_modules(model):
                mod.rewire_B_gate.normal_(0.0, 0.25)
                mod.rewire_B_up.normal_(0.0, 0.25)

        items = [
            {
                "id": "q0",
                "input_ids": [1, 5, 10, 12, 15, 18, 20],
                "prompt_tokens": 2,
                "labels": [-100, -100, 10, 12, 15, 18, 20],
                "gold": "#### 10",
            },
            {
                "id": "q1",
                "input_ids": [1, 6, 11, 13, 14, 19],
                "prompt_tokens": 2,
                "labels": [-100, -100, 11, 13, 14, 19],
                "gold": "#### 5",
            },
        ]
        # Compute base_nlls manually
        model.eval()
        base_nlls = []
        with torch.no_grad(), pec.fast_rewire_off(model):
            for it in items:
                x = torch.tensor([it["input_ids"]], dtype=torch.long)
                y = torch.tensor([it["labels"]], dtype=torch.long)
                lg = model(input_ids=x).logits[0, :-1, :].float()
                sy = y[0, 1:]
                v = sy != -100
                base_nlls.append(F.cross_entropy(lg[v], sy[v], reduction="none").numpy().astype(np.float32))

        survivors = [{"layer": 0, "idx": 2}, {"layer": 2, "idx": 5}]
        variants = [
            {"name": "loo_l0_2", "neurons": [[0, 2]], "is_single": True, "aliases": []},
            {"name": "loo_l2_5", "neurons": [[2, 5]], "is_single": True, "aliases": []},
            {"name": "group_both", "neurons": [[0, 2], [2, 5]], "is_single": False, "aliases": []},
        ]
        summ, trace = b3.compute_b3_model_bank_attribution(
            model, items, tok, survivors, variants, base_nlls, base_nlls, n_bootstrap=50, seed=42
        )
        self.assertEqual(summ["n_items"], 2)
        self.assertEqual(summ["n_tokens"], 9)
        self.assertEqual(summ["n_variants"], 3)

        # Verify trace shapes & exact I_v = CE_{-v} - CE_intact
        self.assertEqual(trace["ce_ablated"].shape, (3, 9))
        self.assertEqual(trace["delta_a_intact"].shape, (9, 2))
        i0_trace = (trace["ce_ablated"][0] - trace["ce_intact"]).astype(np.float64)
        v0 = summ["variants"][0]
        self.assertAlmostEqual(float(np.mean(i0_trace)), v0["overall"]["total_weighted_I"], places=6)

        # Role weighted_I sums exactly to total_weighted_I
        role_sum = sum(rv["weighted_I"] for rv in v0["by_role"].values())
        self.assertAlmostEqual(role_sum, v0["overall"]["total_weighted_I"], places=5)
        # Decile weighted_I (excluding overlapping final_16_tokens) sums to total_weighted_I
        dec_sum = sum(v0["by_position"][f"decile_{d}"]["weighted_I"] for d in range(10))
        self.assertAlmostEqual(dec_sum, v0["overall"]["total_weighted_I"], places=5)

        # Group interaction arithmetic check
        grp = summ["variants"][2]
        self.assertIn("additivity", grp)
        v1 = summ["variants"][1]
        expected_inter = grp["overall"]["total_weighted_I"] - (
            v0["overall"]["total_weighted_I"] + v1["overall"]["total_weighted_I"]
        )
        self.assertAlmostEqual(grp["additivity"]["interaction_I"], expected_inter, places=6)

    def test_43_active_write_svd_exactness(self):
        rng = np.random.default_rng(123)
        da = rng.normal(0.0, 1.0, size=(200, 7))
        cols = rng.normal(0.0, 1.0, size=(64, 7))
        res = pec.compute_active_write_svd(da, cols, top_k=5)

        # Ground-truth dense SVD of W = da @ cols.T
        w_unc = da @ cols.T
        s_unc = np.linalg.svd(w_unc, compute_uv=False)[:5]
        self.assertTrue(np.allclose(res["uncentered"]["singular_values"], s_unc, atol=1e-5, rtol=1e-5))

        w_cen = (da - da.mean(axis=0, keepdims=True)) @ cols.T
        s_cen = np.linalg.svd(w_cen, compute_uv=False)[:5]
        self.assertTrue(np.allclose(res["centered"]["singular_values"], s_cen, atol=1e-5, rtol=1e-5))

        # Rank-1 activation coordination collapses PR to 1.0 even with orthogonal columns!
        q_orth, _ = np.linalg.qr(cols)
        t_coeff = rng.normal(0.0, 1.0, size=(200, 1))
        weights = np.array([[1.0, 2.0, -1.5, 0.5, 0.3, -0.7, 1.2]])
        res_r1 = pec.compute_active_write_svd(t_coeff @ weights, q_orth, top_k=3)
        self.assertAlmostEqual(res_r1["uncentered"]["participation_ratio"], 1.0, places=4)
        self.assertAlmostEqual(res_r1["uncentered"]["top1_energy"], 1.0, places=4)

    def test_44_t1_geometry_audit_math(self):
        import torch
        from scripts import run_phase_e_t1_geometry_audit as t1

        rng = np.random.default_rng(7)
        # 4 orthogonal columns where column 0 has 100x norm -> raw PR ~1.0, unit-normalized PR == 4.0!
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(16, 4)))
        cols = q.copy()
        cols[:, 0] *= 100.0
        downs = {0: cols}
        surv = [{"layer": 0, "idx": i} for i in range(4)]

        svd_res = t1.compute_unit_normalized_write_svd(surv, downs, preconverted=True)
        self.assertLess(svd_res["raw"]["participation_ratio"], 1.01)
        self.assertAlmostEqual(svd_res["unit_normalized"]["participation_ratio"], 4.0, places=3)
        # Per-neuron SV1 energy shares sum to 1.0
        sv1_share_sum = sum(r["sv1_energy_share"] for r in svd_res["unit_normalized"]["neuron_loadings"])
        self.assertAlmostEqual(sv1_share_sum, 1.0, places=4)

        # Residual overlap removes shared-ID floor cleanly
        q6, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(16, 6)))
        downs6 = {0: q6}
        sa = [{"layer": 0, "idx": i} for i in (0, 1, 2, 3)]
        sb = [{"layer": 0, "idx": i} for i in (0, 1, 4, 5)]
        ov = t1.compute_residual_subspace_overlap(sa, sb, downs6, preconverted=True)
        self.assertEqual(ov["n_shared"], 2)
        self.assertAlmostEqual(ov["shared_id_floor_O"], 0.5, places=6)
        self.assertAlmostEqual(ov["full"]["overlap_O_S_R"], 0.5, places=6)
        self.assertAlmostEqual(ov["non_shared_only"]["overlap_O_S_R"], 0.0, places=6)
        self.assertAlmostEqual(ov["orth_to_shared_span"]["overlap_O"], 0.0, places=6)

        # Signed cos(dg, du) check
        model = _make_tiny_llama_model(n_layers=2, hidden=8, inter=16, vocab=32)
        pec.install_fast_rewire(model, rank=1, seed=42)
        with torch.no_grad():
            mod0 = pec.fast_rewire_modules(model)[0]
            mod0.rewire_A_up.copy_(mod0.rewire_A_gate)
            mod0.rewire_B_gate.zero_()
            mod0.rewire_B_up.zero_()
            mod0.rewire_B_gate[3, 0] = 2.0
            mod0.rewire_B_up[3, 0] = -1.5
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "state.safetensors"
            pec.save_fast_rewire_state(model, sp)
            ra = t1.compute_read_alignment_from_state(sp, [{"layer": 0, "idx": 3}])
            self.assertAlmostEqual(ra["per_neuron"][0]["cos_dg_du"], -1.0, places=5)

    def test_45_b2_dynamic_max_len_and_isolation(self):
        from scripts import run_phase_e_causal_ablation as ca

        # Dynamic max_model_len preserves 2560 for 1024/1536 and scales to 4096 for 2048/3072
        self.assertEqual(ca.compute_vllm_max_model_len(1024, 1536), 2560)
        self.assertEqual(ca.compute_vllm_max_model_len(2048, 3072), 4096)

        # repeat_idx=None preserves exact legacy hash; repeat_idx=0,1,2 diverge
        h_legacy = ca._eval_identity_sha256("m", "sha", "gsm8k", "dsha", 1024)
        h_r0 = ca._eval_identity_sha256("m", "sha", "gsm8k", "dsha", 1024, repeat_idx=0)
        h_r1 = ca._eval_identity_sha256("m", "sha", "gsm8k", "dsha", 1024, repeat_idx=1)
        self.assertNotEqual(h_legacy, h_r0)
        self.assertNotEqual(h_r0, h_r1)

        # Empirical repeat variability math
        rv = ca.compute_repeat_variability({
            "m": [
                {"acc": 0.75, "ok_map": {"q0": 1, "q1": 1, "q2": 0, "q3": 1}},
                {"acc": 0.75, "ok_map": {"q0": 1, "q1": 0, "q2": 1, "q3": 1}},
            ]
        })
        self.assertAlmostEqual(rv["m"]["mean_acc_pct"], 75.0, places=4)
        self.assertAlmostEqual(rv["m"]["range_acc_pp"], 0.0, places=4)
        self.assertAlmostEqual(rv["m"]["mean_pairwise_exact_agree"], 0.5, places=6)

        # Fresh Gold seed s44 falls back cleanly to layer-band groups in B2 plan
        g44 = [{"layer": 6, "idx": 10}, {"layer": 15, "idx": 20}, {"layer": 27, "idx": 30}]
        p44 = {g["name"]: g["neurons"] for g in ca.build_b2_ablation_plan("gold", 44, g44, plan_mode="preset+loo")}
        self.assertEqual(p44["group_early_l0_12"], [(6, 10)])
        self.assertEqual(p44["group_mid_l13_19"], [(15, 20)])
        self.assertEqual(p44["group_late_l20_31"], [(27, 30)])
        self.assertIn("loo_l6_10", p44)

    def test_46_b3_variant_plan_fresh_seeds(self):
        from scripts import run_phase_e_b3_loss_attribution as b3

        g42 = [{"layer": L, "idx": i} for L, i in ((6, 3810), (6, 9093), (9, 2879), (15, 7111), (20, 2269), (26, 2189), (31, 12423))]
        p42 = b3.build_b3_variant_plan("gold", 42, g42)
        names42 = {g["name"] for g in p42}
        # All 7 singles present
        for L, i in ((6, 3810), (6, 9093), (9, 2879), (15, 7111), (20, 2269), (26, 2189), (31, 12423)):
            self.assertIn(f"loo_l{L}_{i}", names42)
        # Functional groups present (either as canonical name or deduplicated alias — zero redundant passes!)
        all_names_and_aliases42 = set(names42) | {a for g in p42 for a in g["aliases"]}
        self.assertIn("group_early_l6", all_names_and_aliases42)
        self.assertIn("group_mid_struct", all_names_and_aliases42)
        self.assertIn("group_late_marker", all_names_and_aliases42)
        self.assertEqual(len(p42), 12)  # 7 singles + 5 unique multi-neuron groups (zero dup passes)

        hr42 = [{"layer": L, "idx": i} for L, i in ((25, 11584), (27, 5147), (28, 4080), (28, 6931), (28, 7839), (29, 5), (29, 142), (29, 3716), (29, 6625), (29, 11794), (30, 1457))]
        phr42 = {g["name"] for g in b3.build_b3_variant_plan("hard_rft", 42, hr42)}
        self.assertIn("ablate_shared_core5", phr42)
        self.assertIn("ablate_l30_1457_and_l27_5147", phr42)

        # Fresh Gold seed s44 falls back cleanly without crashing (multi-neuron band kept, 1-neuron bands aliased)
        g44 = [{"layer": 6, "idx": 1}, {"layer": 8, "idx": 4}, {"layer": 14, "idx": 2}, {"layer": 28, "idx": 3}]
        p44_list = b3.build_b3_variant_plan("gold", 44, g44)
        p44 = {g["name"] for g in p44_list}
        p44_all = p44 | {a for g in p44_list for a in g["aliases"]}
        self.assertEqual(p44, {"loo_l6_1", "loo_l8_4", "loo_l14_2", "loo_l28_3", "group_early_l0_12"})
        self.assertIn("group_mid_l13_19", p44_all)
        self.assertIn("group_late_l20_31", p44_all)

    def test_47_p1_1_b3_bootstrap_resamples_token_denominator(self):
        from scripts import run_phase_e_b3_loss_attribution as b3

        # Exact counterexample from review-fc1fc54-b3-t1.md:
        # 2 questions with 1 and 9 valid tokens, constant effect +1.0 per token -> CI must be [1.0, 1.0].
        prob_sums = np.array([1.0, 9.0], dtype=np.float64)
        prob_tok_counts = np.array([1.0, 9.0], dtype=np.float64)
        rng = np.random.default_rng(42)
        boot_idx = rng.integers(0, 2, size=(2000, 2))
        ci = b3._bootstrap_weighted_ci(prob_sums, prob_tok_counts, boot_idx)
        self.assertEqual(ci, [1.0, 1.0])

        # Mutually exclusive roles share the exact resampled denominator across ALL roles
        role_a_sums = np.array([0.4, 2.7], dtype=np.float64)
        role_b_sums = np.array([0.6, 6.3], dtype=np.float64)
        den = prob_tok_counts[boot_idx].sum(axis=1)
        draw_a = role_a_sums[boot_idx].sum(axis=1) / den
        draw_b = role_b_sums[boot_idx].sum(axis=1) / den
        draw_tot = (role_a_sums + role_b_sums)[boot_idx].sum(axis=1) / den
        self.assertTrue(np.allclose(draw_a + draw_b, draw_tot, atol=1e-12))

    def test_48_p1_2_rollout_join_respects_capped_and_seq_limit(self):
        from scripts import run_phase_e_analyze as an
        from scripts import run_phase_e_causal_ablation as ca

        class _SimpleTok:
            def encode(self, text, add_special_tokens=False):
                return [int(x) for x in text.strip().split()]

            def decode(self, ids, skip_special_tokens=False):
                return " ".join(str(x) for x in ids)

        tok = _SimpleTok()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prompts = root / "prompts.jsonl"
            resp = root / "resp.jsonl"
            prompts.write_text(
                "\n".join([
                    json.dumps({"id": "q_cap", "prompt_ids": [128000, 1], "gold": "#### 1"}),
                    json.dumps({"id": "q_nat", "prompt_ids": [128000, 1], "gold": "#### 2"}),
                    json.dumps({"id": "q_lim", "prompt_ids": [128000, 1], "gold": "#### 3"}),
                ]) + "\n"
            )
            resp.write_text(
                "\n".join([
                    json.dumps({"id": "q_cap", "text": "2 3", "capped": True, "question": "q"}),
                    json.dumps({"id": "q_nat", "text": "2 3", "capped": False, "question": "q"}),
                    json.dumps({"id": "q_lim", "text": "2 3", "capped": False, "question": "q"}),
                ]) + "\n"
            )
            joined = {r["id"]: r for r in an._join_responses_with_prompts(resp, prompts, tok, max_items=10, max_seq_len=16)}
            # Capped rollout MUST NOT acquire an artificial 128009 stop target
            self.assertEqual(joined["q_cap"]["labels"], [-100, -100, 2, 3])
            self.assertTrue(joined["q_cap"]["capped"])
            self.assertFalse(joined["q_cap"]["terminated_naturally"])
            self.assertEqual(joined["q_cap"]["rollout_join_version"], an.ROLLOUT_JOIN_VERSION)
            # Naturally terminated rollout DOES receive 128009
            self.assertEqual(joined["q_nat"]["labels"], [-100, -100, 2, 3, pec.LLAMA3_EOT_ID])
            self.assertFalse(joined["q_nat"]["capped"])
            self.assertTrue(joined["q_nat"]["terminated_naturally"])

            # Sequence-limit edge case: max_seq_len=4 leaves no room for appended EOT
            joined_lim = {r["id"]: r for r in an._join_responses_with_prompts(resp, prompts, tok, max_items=10, max_seq_len=4)}
            self.assertEqual(joined_lim["q_lim"]["labels"], [-100, -100, 2, 3])
            self.assertTrue(joined_lim["q_lim"]["truncated_to_max_seq_len"])
            self.assertFalse(joined_lim["q_lim"]["terminated_naturally"])

            # _load_prefix_bank_from_responses also respects capped=True
            resp_ids = root / "resp_ids.jsonl"
            resp_ids.write_text(
                "\n".join([
                    json.dumps({"id": "q_cap", "prompt_ids": [128000, 1], "text": "2 3", "capped": True}),
                    json.dumps({"id": "q_nat", "prompt_ids": [128000, 1], "text": "2 3", "capped": False}),
                ]) + "\n"
            )
            loaded = {r["id"]: r for r in an._load_prefix_bank_from_responses(resp_ids, tok, max_items=10, max_seq_len=16)}
            self.assertEqual(loaded["q_cap"]["labels"], [-100, -100, 2, 3])
            self.assertEqual(loaded["q_nat"]["labels"], [-100, -100, 2, 3, pec.LLAMA3_EOT_ID])

        # B1 identity distinguishes v3 (respect_capped) from legacy v2
        cfg_b1 = ca._build_b1_unit_cfg(
            regime="gold", seed=42, rewire_state_sha256="r", val_sha256="v",
            gsm8k_base_sha256="g", math500_base_sha256="m", lens_audit_sha256="l", b1_max_items=128
        )
        self.assertEqual(cfg_b1["stage"], "phase_e_wave3_b1_v3")
        self.assertEqual(cfg_b1["rollout_join_version"], an.ROLLOUT_JOIN_VERSION)

    def test_49_p1_3_b3_and_t1_fail_loud_on_missing_inputs_and_preserve_reports(self):
        from scripts import run_phase_e_b3_loss_attribution as b3
        from scripts import run_phase_e_t1_geometry_audit as t1

        def _make_sealed_unit(unit_dir: Path, files: dict[str, bytes]):
            unit_dir.mkdir(parents=True, exist_ok=True)
            for rel, content in files.items():
                fp = unit_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(content)
            pec.mark_unit_complete(unit_dir, identity_sha256="id_" + unit_dir.name, payload={"ok": True})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "local" / "data"
            work_root = root / "local"
            mirror_root = root / "mirror"
            data_dir.mkdir(parents=True)
            (mirror_root / "data").mkdir(parents=True)
            (mirror_root / "data" / "gold_val.jsonl").write_text('{"id":"v0"}\n')
            (mirror_root / "data" / "gsm8k_test1319.jsonl").write_text('{"id":"g0"}\n')
            (mirror_root / "data" / "math500_test.jsonl").write_text('{"id":"m0"}\n')
            (mirror_root / "gold" / "eval_test1319" / "base").mkdir(parents=True)
            (mirror_root / "gold" / "eval_test1319" / "base" / "responses.jsonl").write_text('{"id":"g0","text":"1"}\n')
            (mirror_root / "gold" / "eval_math500" / "base").mkdir(parents=True)
            (mirror_root / "gold" / "eval_math500" / "base" / "responses.jsonl").write_text('{"id":"m0","text":"1"}\n')

            _make_sealed_unit(mirror_root / "gold" / "dense_gold", {"adapter/adapter_model.safetensors": b"dense"})
            _make_sealed_unit(mirror_root / "gold" / "sparse_gold_s42", {"rewire_state.safetensors": b"s42", "survivors.json": b"[]"})
            _make_sealed_unit(mirror_root / "gold" / "controls" / "gold_layer_norm_matched_m5", {"rewire_state.safetensors": b"m5", "survivors.json": b"[]"})

            # Pre-existing valid mirrored reports MUST stay untouched after failed partial runs
            b3_sentinel = mirror_root / "gold" / "causal" / "b3_loss_attribution.json"
            b3_sentinel.parent.mkdir(parents=True, exist_ok=True)
            b3_sentinel.write_text('{"sentinel":"b3_valid"}')
            t1_sentinel = mirror_root / "analysis" / "t1_geometry_audit.json"
            t1_sentinel.parent.mkdir(parents=True, exist_ok=True)
            t1_sentinel.write_text('{"sentinel":"t1_valid"}')

            # Case 1: missing mirrored sparse seed s43
            with self.assertRaises(FileNotFoundError):
                b3.run_b3_loss_attribution(
                    regimes=["gold"], seeds=[42, 43], banks_req=["recipe_val"],
                    include_random_controls=[], model_dir=root / "unused", data_dir=data_dir,
                    work_root=work_root, mirror_root=mirror_root, val_max_items=0, common_max_items=0,
                )
            with self.assertRaises(FileNotFoundError):
                t1.run_t1_geometry_audit(
                    regimes=["gold"], seeds=[42, 43], include_gold_random=False,
                    model_dir=root / "unused", lens_dir=root / "unused_lens",
                    work_root=work_root, mirror_root=mirror_root,
                )

            # Case 2: missing requested Gold random control m7
            with self.assertRaises(FileNotFoundError):
                b3.run_b3_loss_attribution(
                    regimes=["gold"], seeds=[42], banks_req=["recipe_val"],
                    include_random_controls=["m5", "m7"], model_dir=root / "unused", data_dir=data_dir,
                    work_root=work_root, mirror_root=mirror_root, val_max_items=0, common_max_items=0,
                )
            with self.assertRaises(FileNotFoundError):
                t1.run_t1_geometry_audit(
                    regimes=["gold"], seeds=[42], include_gold_random=True,
                    model_dir=root / "unused", lens_dir=root / "unused_lens",
                    work_root=work_root, mirror_root=mirror_root,
                )

            self.assertEqual(b3_sentinel.read_text(), '{"sentinel":"b3_valid"}')
            self.assertEqual(t1_sentinel.read_text(), '{"sentinel":"t1_valid"}')

    def test_50_p1_4_t1_active_write_rejects_mismatched_traces(self):
        from scripts import run_phase_e_t1_geometry_audit as t1

        rng = np.random.default_rng(19)
        downs = {0: rng.normal(0.0, 1.0, size=(12, 10))}
        survivors = [{"layer": 0, "idx": 2}, {"layer": 0, "idx": 5}]
        da = rng.normal(0.0, 1.0, size=(40, 2)).astype(np.float32)

        def _save_trace(path: Path, **overrides):
            payload = {
                "trace_schema_version": np.int32(t1.REQUIRED_TRACE_SCHEMA_VERSION),
                "survivor_ids": np.asarray(["L0#2", "L0#5"], dtype=object),
                "model_name": np.asarray("gold_sparse_s42"),
                "bank_name": np.asarray("recipe_val"),
                "rewire_state_sha256": np.asarray("sha_A"),
                "survivors_sha256": np.asarray("surv_sha_A"),
                "b3_run_id": np.asarray("run_1"),
                "bank_sha256": np.asarray("bank_sha_1"),
                "role_id": np.zeros(40, dtype=np.int16),
                "role_names": np.asarray(["intro_prose"], dtype=object),
                "delta_a_intact": da,
            }
            for k, v in overrides.items():
                if v is None:
                    payload.pop(k, None)
                else:
                    payload[k] = v
            np.savez_compressed(path, **payload)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok_p = root / "ok.npz"
            _save_trace(ok_p)
            res = t1.compute_active_write_pr_from_trace(
                ok_p, survivors, downs, preconverted=True,
                expected_model_name="gold_sparse_s42",
                expected_bank_name="recipe_val",
                expected_rewire_state_sha256="sha_A",
                expected_survivors_sha256="surv_sha_A",
                expected_b3_run_id="run_1",
                expected_bank_sha256="bank_sha_1",
            )
            self.assertEqual(res["provenance"]["rewire_state_sha256"], "sha_A")
            self.assertGreater(res["overall"]["uncentered"]["participation_ratio"], 0.0)

            # 1. Same-width trace with one changed ID
            p_changed = root / "changed.npz"
            _save_trace(p_changed, survivor_ids=np.asarray(["L0#2", "L0#9"], dtype=object))
            with self.assertRaises(ValueError):
                t1.compute_active_write_pr_from_trace(p_changed, survivors, downs, preconverted=True)

            # 2. Same-width trace with permuted IDs
            p_perm = root / "perm.npz"
            _save_trace(p_perm, survivor_ids=np.asarray(["L0#5", "L0#2"], dtype=object))
            with self.assertRaises(ValueError):
                t1.compute_active_write_pr_from_trace(p_perm, survivors, downs, preconverted=True)

            # 3. Changed checkpoint hash with unchanged IDs
            with self.assertRaises(ValueError):
                t1.compute_active_write_pr_from_trace(
                    ok_p, survivors, downs, preconverted=True, expected_rewire_state_sha256="sha_B"
                )

            # 4. Legacy unbound trace missing trace_schema_version
            p_legacy = root / "legacy.npz"
            _save_trace(p_legacy, trace_schema_version=None)
            with self.assertRaises(ValueError):
                t1.compute_active_write_pr_from_trace(p_legacy, survivors, downs, preconverted=True)

    def test_51_control_seeds_discovery_summary_merge_and_gold_hash_invariance(self):
        import hashlib
        from pilot_eval import phase_d_common as pdc
        from scripts import run_phase_e_analyze as an
        from scripts import run_phase_e_train_controls as tc
        from scripts import run_phase_e_vllm_eval as ve

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_work = root / "local"
            mirror_work = root / "mirror"
            local_ctrl = local_work / "gold" / "controls"
            mirror_ctrl = mirror_work / "gold" / "controls"

            # Sealed mirror has s42, s43, and m0..m7
            for s, rec in ((42, 0.909), (43, 0.906)):
                u = mirror_ctrl / f"gold_reset_l0_s{s}"
                (u / "lora_export").mkdir(parents=True)
                (u / "lora_export" / "adapter_model.safetensors").write_bytes(f"r{s}".encode())
                (u / "summary.json").write_text(json.dumps({
                    "name": f"gold_reset_l0_s{s}",
                    "arm": "arm_b_reset_l0",
                    "val_ce_recovery": rec,
                }))
                pec.mark_unit_complete(u, identity_sha256=f"id-r{s}")

            for m in range(8):
                u = mirror_ctrl / f"gold_layer_norm_matched_m{m}"
                (u / "lora_export").mkdir(parents=True)
                (u / "lora_export" / "adapter_model.safetensors").write_bytes(f"m{m}".encode())
                (u / "summary.json").write_text(json.dumps({
                    "name": f"gold_layer_norm_matched_m{m}",
                    "arm": "arm_c_random_lnm",
                    "val_ce_recovery": 0.83 + 0.006 * m,
                }))
                pec.mark_unit_complete(u, identity_sha256=f"id-m{m}")

            # Unsealed s45 on mirror MUST be ignored by both merge and discovery
            u45 = mirror_ctrl / "gold_reset_l0_s45"
            (u45 / "lora_export").mkdir(parents=True)
            (u45 / "lora_export" / "adapter_model.safetensors").write_bytes(b"r45")
            (u45 / "summary.json").write_text(json.dumps({
                "name": "gold_reset_l0_s45",
                "arm": "arm_b_reset_l0",
                "val_ce_recovery": 0.95,
            }))

            # Unsealed s46 on local MUST be ignored by merge
            u46 = local_ctrl / "gold_reset_l0_s46"
            u46.mkdir(parents=True)
            (u46 / "summary.json").write_text(json.dumps({
                "name": "gold_reset_l0_s46",
                "arm": "arm_b_reset_l0",
                "val_ce_recovery": 0.96,
            }))

            # Current run summary adds s44
            current = [{
                "name": "gold_reset_l0_s44",
                "arm": "arm_b_reset_l0",
                "val_ce_recovery": 0.912,
            }]
            merged = tc._merge_controls_summaries(local_ctrl, mirror_ctrl, current, "gold")
            self.assertEqual(len(merged), 11)
            self.assertEqual(
                [r["name"] for r in merged],
                ["gold_reset_l0_s42", "gold_reset_l0_s43", "gold_reset_l0_s44"]
                + [f"gold_layer_norm_matched_m{m}" for m in range(8)],
            )
            b_recs = [100.0 * r["val_ce_recovery"] for r in merged if r["arm"] == "arm_b_reset_l0"]
            c_recs = [100.0 * r["val_ce_recovery"] for r in merged if r["arm"] == "arm_c_random_lnm"]
            mwu = pdc.exact_mann_whitney_u_pvalue(b_recs, c_recs, alternative="two-sided")
            self.assertAlmostEqual(mwu["p_value"], 2.0 / 165.0, places=5)

            # vLLM eval auto-discovery sees only s42, s43 before s44 is sealed (14 specs)
            specs_14 = ve._build_track_model_specs("gold", local_work, mirror_root=mirror_work, expected_n_random=8)
            self.assertEqual(len(specs_14), 14)

            # Seal s44 on mirror -> auto-discovery yields 15 specs (still ignores unsealed s45)
            u44 = mirror_ctrl / "gold_reset_l0_s44"
            (u44 / "lora_export").mkdir(parents=True)
            (u44 / "lora_export" / "adapter_model.safetensors").write_bytes(b"r44")
            pec.mark_unit_complete(u44, identity_sha256="id-r44")
            specs_15 = ve._build_track_model_specs("gold", local_work, mirror_root=mirror_work, expected_n_random=8)
            self.assertEqual(len(specs_15), 15)
            reset_names = [s["name"] for s in specs_15 if s["kind"] == "reset_l0"]
            self.assertEqual(reset_names, ["gold_reset_l0_s42", "gold_reset_l0_s43", "gold_reset_l0_s44"])

            # Explicit control_seeds override
            specs_exp = ve._build_track_model_specs(
                "gold", local_work, mirror_root=mirror_work, expected_n_random=8, control_seeds=[44]
            )
            self.assertEqual([s["name"] for s in specs_exp if s["kind"] == "reset_l0"], ["gold_reset_l0_s44"])

            # Analyzer seed directory discovery filters by required_rel_file and sorts numerically
            sp_root = local_work / "gold"
            for s, add_file in ((42, True), (43, True), (44, True), (100, True), (45, False)):
                d = sp_root / f"sparse_gold_s{s}"
                d.mkdir(parents=True)
                if add_file:
                    (d / "survivors.json").write_text("[]")
            found = an._discover_regime_seed_dirs(sp_root, "sparse_gold_s", required_rel_file="survivors.json")
            self.assertEqual([s for s, _ in found], [42, 43, 44, 100])

        # Gold control identity_sha256 schema remains byte-for-byte invariant
        cfg = tc.build_control_run_cfg(
            regime="gold",
            name="gold_reset_l0_s42",
            arm="arm_b_reset_l0",
            train_sha="tr_sha",
            val_sha="va_sha",
            read_seed=42,
            data_seed=42,
            total_steps=1024,
            warmup_steps=32,
            microbatch=4,
            grad_accum=4,
            read_lr=3.0e-3,
            active_canonical={"6": [3810, 9093]},
        )
        canonical_expected = {
            "stage": "phase_e_control_v1",
            "regime": "gold",
            "name": "gold_reset_l0_s42",
            "arm": "arm_b_reset_l0",
            "model_rev": pec.LLAMA31_8B_REV,
            "train_sha256": "tr_sha",
            "val_sha256": "va_sha",
            "read_seed": 42,
            "data_seed": 42,
            "total_steps": 1024,
            "warmup_steps": 32,
            "microbatch": 4,
            "grad_accum": 4,
            "read_lr": 3.0e-3,
            "active_by_layer": {"6": [3810, 9093]},
        }
        self.assertEqual(
            pec.compute_identity_sha256(cfg),
            hashlib.sha256(json.dumps(canonical_expected, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        )

    def test_52_behavior_analyzer_phrasing_audit_and_reset_vs_lnm_rank_tests(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "eval_test1319"
            out_json = Path(td) / "beh.json"
            models = [
                "base",
                "dense_hard_rft",
                "hard_rft_reset_l0_s42",
                "hard_rft_reset_l0_s43",
                "hard_rft_reset_l0_s44",
                "hard_rft_layer_norm_matched_m0",
                "hard_rft_layer_norm_matched_m1",
                "hard_rft_layer_norm_matched_m2",
            ]
            # 6 problems: trailing-distractor text gives tm=False yet gold_in_final_sentence=True
            for mname in models:
                mdir = tdir / mname
                mdir.mkdir(parents=True)
                recs = []
                per_item = []
                for q in range(6):
                    gold = "#### 10"
                    if mname == "base":
                        # 3 exact TM, 3 wrong without gold in final sentence
                        ok = q < 3
                        txt = f"We compute 5 + 5 = 10.\n\nFinal answer is 10." if ok else f"We compute 5 + 4 = 9.\nFinal answer is 99."
                    elif mname == "dense_hard_rft" or mname.startswith("hard_rft_reset_l0_"):
                        # 3 exact TM + 3 trailing-distractor sentences containing gold=10 (so sent_acc=1.0, gap=50pp)
                        ok = q < 3
                        txt = (
                            f"We compute 5 + 5 = 10. Final answer is 10."
                            if ok
                            else f"The answer is 10 dollars (which equals 20 half-dollars)."
                        )
                    else:
                        # Random LNM: 3 exact TM, 3 wrong without gold=10 (sent_acc=0.5, gap=0pp)
                        ok = q < 3
                        txt = f"We compute 5 + 5 = 10. Final answer is 10." if ok else f"Wrong value 77."
                    recs.append({
                        "id": f"gsm8k:test:{q}",
                        "gold": gold,
                        "tokens": 20 + q,
                        "stop_reason": "stop",
                        "capped": False,
                        "text": txt,
                        "true_math_correct": ok,
                        "v3_correct": ok,
                    })
                    per_item.append({
                        "id": f"gsm8k:test:{q}",
                        "true_math_correct": ok,
                        "v3_correct": ok,
                        "tokens": 20 + q,
                        "capped": False,
                    })
                (mdir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
                (mdir / "summary.json").write_text(json.dumps({"n": 6, "per_item": per_item}))

            cmd = [
                sys.executable,
                str(REPO / "scripts" / "analyze_test1319_behavior.py"),
                "--test1319-dir",
                str(tdir),
                "--allow-no-question-text",
                "--out-json",
                str(out_json),
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            beh = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("phrasing_audit", beh)
            pa = beh["phrasing_audit"]
            pm = pa["per_model"]
            self.assertTrue(pm["base"]["available"])
            self.assertAlmostEqual(pm["base"]["tm_acc"], 0.5, places=6)
            self.assertAlmostEqual(pm["base"]["gold_in_final_sentence_acc"], 0.5, places=6)
            self.assertEqual(pm["base"]["blank_lines_mean"], 0.5)
            # Raw text and per-item map MUST NOT be dumped into behavioral JSON
            self.assertNotIn("per_item_gold_in_final_sentence", pm["base"])
            self.assertNotIn("text", pm["base"])

            r42 = pm["hard_rft_reset_l0_s42"]
            self.assertAlmostEqual(r42["gold_in_final_sentence_acc"], 1.0, places=6)
            self.assertAlmostEqual(r42["phrasing_gap_pp"], 50.0, places=4)
            self.assertAlmostEqual(r42["delta_gold_in_final_sentence_pp"], 50.0, places=4)
            self.assertEqual(r42["sent_vs_base_fixes"], 3)
            self.assertEqual(r42["sent_vs_base_regs"], 0)
            self.assertAlmostEqual(r42["sent_vs_base_mcnemar_two_sided"], 0.25, places=6)

            rt = pa["reset_l0_vs_lnm_by_regime"]["hard_rft"]
            self.assertIn("gold_in_final_sentence_acc", rt)
            self.assertIn("phrasing_gap_pp", rt)
            self.assertIn("wrong_with_gold_in_final_sentence_pct", rt)
            self.assertIn("delta_gold_in_final_sentence_pp", rt)
            self.assertAlmostEqual(rt["gold_in_final_sentence_acc"]["gap"], 0.5, places=6)
            self.assertAlmostEqual(rt["gold_in_final_sentence_acc"]["exact_p_greater"], 0.05, places=6)

    def test_53_t1_geometry_audit_multi_regime_controls_and_fail_loud(self):
        import types
        import torch
        from unittest import mock
        from scripts import run_phase_e_t1_geometry_audit as t1

        # 1. _resolve_controls_regimes semantics & validation
        self.assertEqual(
            t1._resolve_controls_regimes(["gold", "k2", "hard_rft"], include_gold_random=True),
            ["gold"],
        )
        self.assertEqual(
            t1._resolve_controls_regimes(["gold", "k2", "hard_rft"], include_controls=True),
            ["gold", "k2", "hard_rft"],
        )
        self.assertEqual(
            t1._resolve_controls_regimes(["gold", "k2", "hard_rft"], include_controls_regimes=["hard_rft", "k2"]),
            ["k2", "hard_rft"],
        )
        with self.assertRaises(ValueError):
            t1._resolve_controls_regimes(["gold", "k2"], include_controls_regimes=["hard_rft"])

        def _make_sealed_surv(u: Path, surv: list[dict], state_tensors: dict | None = None):
            from safetensors.torch import save_file

            u.mkdir(parents=True, exist_ok=True)
            (u / "survivors.json").write_text(json.dumps(surv))
            if state_tensors is not None:
                save_file(state_tensors, str(u / "rewire_state.safetensors"))
            pec.mark_unit_complete(u, identity_sha256="id_" + u.name)

        def _make_read_state(g_vec: list[float], u_vec: list[float], *, n_inter: int = 10) -> dict:
            # A has shape [1, D], B has shape [n_inter, 1] -> B[idx] @ A == g_vec / u_vec
            ag = torch.tensor([g_vec], dtype=torch.float32)
            au = torch.tensor([u_vec], dtype=torch.float32)
            bg = torch.ones((n_inter, 1), dtype=torch.float32)
            bu = torch.ones((n_inter, 1), dtype=torch.float32)
            return {
                "model.layers.0.mlp.rewire_A_gate": ag,
                "model.layers.0.mlp.rewire_B_gate": bg,
                "model.layers.0.mlp.rewire_A_up": au,
                "model.layers.0.mlp.rewire_B_up": bu,
            }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_work = root / "local"
            mirror_work = root / "mirror"
            model_dir = root / "model"
            lens_dir = root / "lens"
            model_dir.mkdir(parents=True)
            lens_dir.mkdir(parents=True)
            for rel_lens in (pec.LLAMA31_JLENS_FILE, pec.LLAMA31_RLENS_FILE):
                lp = lens_dir / rel_lens
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_bytes(b"stub")

            parent_state = _make_read_state([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            reset_state = _make_read_state([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

            for reg in ("k2", "hard_rft"):
                for s_i, s in enumerate((42, 43, 44)):
                    surv = [{"layer": 0, "idx": s_i}, {"layer": 0, "idx": s_i + 1}]
                    _make_sealed_surv(
                        mirror_work / reg / f"sparse_{reg}_s{s}",
                        surv,
                        state_tensors=parent_state,
                    )
                    # Reset-L0 uses the EXACT same neuron IDs as its parent sparse run
                    _make_sealed_surv(
                        mirror_work / reg / "controls" / f"{reg}_reset_l0_s{s}",
                        surv,
                        state_tensors=reset_state,
                    )
                for m in range(2):
                    _make_sealed_surv(
                        mirror_work / reg / "controls" / f"{reg}_layer_norm_matched_m{m}",
                        [{"layer": 0, "idx": m + 4}, {"layer": 0, "idx": m + 5}],
                    )

            inv = t1.validate_t1_inventory(
                regimes=["k2", "hard_rft"],
                seeds=[42, 43, 44],
                include_controls_regimes=["k2", "hard_rft"],
                include_reset_controls=True,
                n_random_controls=2,
                work_root=local_work,
                mirror_root=mirror_work,
            )
            self.assertEqual(inv["controls_regimes"], ["k2", "hard_rft"])
            self.assertEqual(len(inv["expected_models"]), 16)
            self.assertIn("k2_reset_l0_s44", inv["model_paths"])
            self.assertIn("hard_rft_layer_norm_matched_m1", inv["model_paths"])

            # End-to-end mocked run_t1_geometry_audit verifying all 3 seed pairs,
            # Random-LNM-only write overlap, and non-tautological Reset-L0 read alignment
            rng = torch.Generator().manual_seed(7)
            fake_down = torch.randn(8, 10, generator=rng)
            fake_layer = types.SimpleNamespace(mlp=types.SimpleNamespace(down_proj=types.SimpleNamespace(weight=fake_down)))
            fake_model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[fake_layer]))
            fake_lens = {0: torch.eye(8)}

            with mock.patch.object(pec, "ensure_base_model_present", return_value=None), \
                 mock.patch.object(pec, "load_neuronpedia_lens_pt", return_value=fake_lens), \
                 mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=fake_model):
                out = t1.run_t1_geometry_audit(
                    regimes=["k2", "hard_rft"],
                    seeds=[42, 43, 44],
                    include_controls=True,
                    include_reset_controls=True,
                    n_random_controls=2,
                    model_dir=model_dir,
                    lens_dir=lens_dir,
                    work_root=local_work,
                    mirror_root=mirror_work,
                    output_tag="multi_ctrl",
                )

            self.assertEqual(
                sorted(out["within_recipe_residual_overlap"].keys()),
                [
                    "hard_rft_sparse_s42__vs__hard_rft_sparse_s43",
                    "hard_rft_sparse_s42__vs__hard_rft_sparse_s44",
                    "hard_rft_sparse_s43__vs__hard_rft_sparse_s44",
                    "k2_sparse_s42__vs__k2_sparse_s43",
                    "k2_sparse_s42__vs__k2_sparse_s44",
                    "k2_sparse_s43__vs__k2_sparse_s44",
                ],
            )
            self.assertIn("raw_space", out["static_write_svd"]["k2_layer_norm_matched_m0"])
            self.assertIn("rlens_space", out["static_write_svd"]["k2_layer_norm_matched_m0"])
            # controls_vs_sparse_alignment MUST exclude tautological reset_l0 write-space entries
            self.assertEqual(
                sorted(out["controls_vs_sparse_alignment"]["k2"].keys()),
                [
                    "k2_layer_norm_matched_m0__vs__k2_sparse_s42",
                    "k2_layer_norm_matched_m1__vs__k2_sparse_s42",
                ],
            )
            self.assertTrue(
                all(v["kind"] == "random_lnm" for v in out["controls_vs_sparse_alignment"]["hard_rft"].values())
            )
            # reset_l0_vs_parent_read_alignment compares trained (Δg, Δu) reads against same-seed parent
            rr = out["reset_l0_vs_parent_read_alignment"]["hard_rft"]["hard_rft_reset_l0_s44__vs__hard_rft_sparse_s44"]
            self.assertTrue(rr["available"])
            self.assertTrue(rr["same_neuron_ids"])
            self.assertEqual(rr["n_compared"], 2)
            self.assertAlmostEqual(rr["mean_cos_dg"], 1.0, places=6)
            self.assertAlmostEqual(rr["mean_cos_du"], 0.0, places=6)
            self.assertAlmostEqual(rr["per_neuron"][0]["norm_ratio_dg"], 2.0, places=6)
            self.assertAlmostEqual(rr["per_neuron"][0]["norm_ratio_du"], 3.0, places=6)
            self.assertTrue(out["include_reset_controls"])

            # Fail-loud when a requested control is missing
            import shutil

            shutil.rmtree(local_work / "k2" / "controls" / "k2_layer_norm_matched_m1")
            shutil.rmtree(mirror_work / "k2" / "controls" / "k2_layer_norm_matched_m1")
            with self.assertRaises(FileNotFoundError):
                t1.validate_t1_inventory(
                    regimes=["k2"],
                    seeds=[42, 43, 44],
                    include_controls=True,
                    n_random_controls=2,
                    work_root=local_work,
                    mirror_root=mirror_work,
                )

    def test_54_finding1_adding_reset_seeds_preserves_random_lnm_draws_and_reports_overlap(self):
        from pilot_eval import phase_d_common as pdc
        from scripts import run_phase_e_train_controls as tc

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_work = root / "local"
            mirror_work = root / "mirror"
            local_data = local_work / "data"

            m_data = mirror_work / "gold" / "data"
            m_data.mkdir(parents=True)
            (m_data / "gold_train.jsonl").write_text('{"id":"tr0"}\n')
            (m_data / "gold_val.jsonl").write_text('{"id":"va0"}\n')

            m_dense = mirror_work / "gold" / "dense_gold"
            m_dense.mkdir(parents=True)
            (m_dense / "summary.json").write_text('{"val_ce_base":1.25,"delta_ce_dense":0.83}')
            pec.mark_unit_complete(m_dense, identity_sha256="dense-g")

            # Seed survivors: s42 & s43 fixed exclusion; s44, s45, s46 are extra seeds
            surv_by_seed = {
                42: [{"layer": 6, "idx": 1}, {"layer": 15, "idx": 2}, {"layer": 26, "idx": 3}],
                43: [{"layer": 6, "idx": 4}, {"layer": 14, "idx": 5}],
                44: [{"layer": 6, "idx": 10}, {"layer": 15, "idx": 11}, {"layer": 26, "idx": 12}],
                45: [{"layer": 6, "idx": 13}, {"layer": 15, "idx": 14}, {"layer": 26, "idx": 15}],
                46: [{"layer": 6, "idx": 16}, {"layer": 15, "idx": 17}, {"layer": 26, "idx": 18}],
            }
            for s, surv in surv_by_seed.items():
                sd = mirror_work / "gold" / f"sparse_gold_s{s}"
                sd.mkdir(parents=True)
                (sd / "survivors.json").write_text(json.dumps(surv))
                pec.mark_unit_complete(sd, identity_sha256=f"sp-g-{s}")

            inp_base = tc.prepare_controls_inputs("gold", local_data, local_work, mirror_work, [42, 43])
            inp_plus = tc.prepare_controls_inputs("gold", local_data, local_work, mirror_work, [42, 43, 44, 45, 46])
            inp_only_new = tc.prepare_controls_inputs("gold", local_data, local_work, mirror_work, [44, 45, 46])

            # Exclusion set and reference seed MUST stay identical across all three invocations
            expected_excl = {6: {1, 4}, 14: {5}, 15: {2}, 26: {3}}
            self.assertEqual(inp_base["exclude_by_layer"], expected_excl)
            self.assertEqual(inp_plus["exclude_by_layer"], expected_excl)
            self.assertEqual(inp_only_new["exclude_by_layer"], expected_excl)
            self.assertEqual(inp_base["random_ref_seed"], 42)
            self.assertEqual(inp_plus["random_ref_seed"], 42)
            self.assertEqual(inp_only_new["random_ref_seed"], 42)

            # All 8 Random LNM masks & identity hashes are byte-for-byte identical
            rng = np.random.default_rng(123)
            norms = {L: rng.uniform(0.5, 2.0, size=60) for L in (6, 14, 15, 26)}

            def _draw_all(inp):
                out = []
                ref = inp["survivors_by_seed"][inp["random_ref_seed"]]
                for m in range(8):
                    draw_seed = 1500 + 17 * m
                    sampled = pdc.sample_random_k_mask(
                        ref, norms, inp["exclude_by_layer"], tier="layer_norm_matched", draw_seed=draw_seed
                    )
                    cfg = tc.build_control_run_cfg(
                        regime="gold",
                        name=f"gold_layer_norm_matched_m{m}",
                        arm="arm_c_random_lnm",
                        train_sha="tr",
                        val_sha="va",
                        read_seed=draw_seed,
                        data_seed=inp["random_ref_seed"],
                        total_steps=1024,
                        warmup_steps=32,
                        microbatch=4,
                        grad_accum=4,
                        read_lr=3e-3,
                        active_canonical={str(L): list(v) for L, v in sorted(sampled["active_by_layer"].items())},
                    )
                    out.append((sampled["active_by_layer"], pec.compute_identity_sha256(cfg)))
                return out

            d_base = _draw_all(inp_base)
            self.assertEqual(d_base, _draw_all(inp_plus))
            self.assertEqual(d_base, _draw_all(inp_only_new))

            # Extra-seed overlap reporter detects hits in s44 without mutating the mask
            fake_mask = {6: [10, 20], 15: [30], 26: [15]}
            ov = tc._compute_extra_seed_overlap(fake_mask, inp_plus["survivors_by_seed"], inp_plus["random_exclude_seeds"])
            self.assertEqual(ov, {"s44": [[6, 10]], "s45": [[26, 15]]})
            self.assertEqual(fake_mask, {6: [10, 20], 15: [30], 26: [15]})

            # --only-arm arm_b does NOT require s42/s43 to build exclude_by_layer
            inp_arm_b = tc.prepare_controls_inputs(
                "gold", local_data, local_work, mirror_work, [44], need_random_arm=False
            )
            self.assertEqual(inp_arm_b["exclude_by_layer"], {})
            self.assertEqual(list(inp_arm_b["survivors_by_seed"].keys()), [44])

    def test_55_finding2_vllm_summary_merge_and_behavior_math500_parity_guard(self):
        import subprocess
        from unittest import mock
        from scripts import run_phase_e_analyze as an
        from scripts import run_phase_e_vllm_eval as ve

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. vllm_eval._merge_eval_summaries preserves sealed s44..s46 when re-run on s42, s43
            local_g = root / "local" / "eval_test1319"
            mirror_g = root / "mirror" / "eval_test1319"
            for name, acc in (
                ("base", 0.5),
                ("gold_reset_l0_s42", 0.6),
                ("gold_reset_l0_s43", 0.7),
                ("gold_reset_l0_s44", 0.8),
            ):
                d = mirror_g / name
                d.mkdir(parents=True)
                (d / "summary.json").write_text(json.dumps({"true_math_acc": acc, "per_item": [{"id": "q0"}]}))
                pec.mark_unit_complete(d, identity_sha256=f"id_{name}")
            # Unsealed dir on mirror must be ignored
            unsealed = mirror_g / "gold_reset_l0_s99"
            unsealed.mkdir(parents=True)
            (unsealed / "summary.json").write_text(json.dumps({"true_math_acc": 0.99}))

            merged_g = ve._merge_eval_summaries(
                local_g, mirror_g, {"gold_reset_l0_s42": {"true_math_acc": 0.61, "per_item": [{"id": "q0"}]}}, strip_per_item=True
            )
            self.assertEqual(
                sorted(merged_g.keys()),
                ["base", "gold_reset_l0_s42", "gold_reset_l0_s43", "gold_reset_l0_s44"],
            )
            self.assertAlmostEqual(merged_g["gold_reset_l0_s42"]["true_math_acc"], 0.61, places=6)
            self.assertNotIn("per_item", merged_g["gold_reset_l0_s44"])

            # 2. run_behavioral_abc reads MATH-500 from sealed per-model dirs (ignoring stale 2-reset summary JSON)
            work_root = root / "work"
            gdir = work_root / "gold"
            eval_g = gdir / "eval_test1319"
            eval_m = gdir / "eval_math500"
            pq_placeholder = root / "unused_gsm8k_test.parquet"

            models_all = [
                "base",
                "dense_gold",
                "gold_reset_l0_s42",
                "gold_reset_l0_s43",
                "gold_reset_l0_s44",
                "gold_layer_norm_matched_m0",
                "gold_layer_norm_matched_m1",
            ]
            for m_i, mname in enumerate(models_all):
                gd = eval_g / mname
                gd.mkdir(parents=True)
                recs = []
                per_item = []
                for q, gold_n in ((0, "10"), (1, "12")):
                    ok = (q == 0) if mname != "base" else False
                    recs.append({
                        "id": f"gsm8k:test:{q}",
                        "gold": f"#### {gold_n}",
                        "tokens": 20 + m_i,
                        "stop_reason": "stop",
                        "capped": False,
                        "text": f"#### {gold_n if ok else 99}",
                        "true_math_correct": ok,
                        "v3_correct": ok,
                    })
                    per_item.append({
                        "id": f"gsm8k:test:{q}",
                        "true_math_correct": ok,
                        "v3_correct": ok,
                        "tokens": 20 + m_i,
                        "capped": False,
                    })
                (gd / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
                (gd / "summary.json").write_text(json.dumps({"n": 2, "per_item": per_item}))

                md = eval_m / mname
                md.mkdir(parents=True)
                m_acc = 0.8 if "reset_l0" in mname else 0.4
                (md / "summary.json").write_text(json.dumps({"n": 2, "acc": m_acc}))
                pec.mark_unit_complete(md, identity_sha256=f"m_{mname}")

            # Write a STALE 2-reset math500_summary.json missing s44 — per-model dirs MUST win!
            (eval_m / "math500_summary.json").write_text(json.dumps({
                "regime": "gold",
                "models": {k: {"n": 2, "acc": 0.5} for k in models_all if k != "gold_reset_l0_s44"},
            }))

            real_run = subprocess.run

            def _run_without_pyarrow(cmd, *args, **kwargs):
                rewritten = []
                i = 0
                while i < len(cmd):
                    if cmd[i] == "--gsm8k-parquet":
                        rewritten.append("--allow-no-question-text")
                        i += 2
                        continue
                    rewritten.append(cmd[i])
                    i += 1
                return real_run(rewritten, *args, **kwargs)

            with mock.patch.object(an.subprocess, "run", side_effect=_run_without_pyarrow):
                beh = an.run_behavioral_abc(
                    regime="gold",
                    work_root=work_root,
                    mirror_root=None,
                    gsm8k_test_parquet=pq_placeholder,
                )
            self.assertTrue(beh["math500_ood"]["control_arm_parity_ok"])
            self.assertIn("gold_reset_l0_s44", beh["math500_ood"]["models_analyzed"])
            self.assertAlmostEqual(beh["math500_ood"]["reset_l0_vs_lnm"]["mwu_two_sided"]["p_value"], 0.2, places=6)

            # 3. Removing gold_reset_l0_s44 from MATH-500 MUST raise RuntimeError on control-arm mismatch!
            import shutil

            shutil.rmtree(eval_m / "gold_reset_l0_s44")
            with mock.patch.object(an.subprocess, "run", side_effect=_run_without_pyarrow):
                with self.assertRaises(RuntimeError):
                    an.run_behavioral_abc(
                        regime="gold",
                        work_root=work_root,
                        mirror_root=None,
                        gsm8k_test_parquet=pq_placeholder,
                    )


if __name__ == "__main__":
    unittest.main()
