"""CPU unit tests for Pre-Phase-C Diagnostics (D1: centered/post-RMSNorm PR + exact KL; D2: Step-32 top-K truncation)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import rewire_module as rm  # noqa: E402
from scripts import run_phase_c_diagnostics as diag  # noqa: E402


class _TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(x)) for x in ids if not (skip_special_tokens and int(x) in (0, 2))) + " #### 5"


def _make_tiny_qwen(seed: int = 11) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(cfg).float().eval()
    return model


def _write_fake_dense_adapter(ad_dir: Path, model: Qwen2ForCausalLM, *, rank: int = 1, scale_val: float = 0.08, seed: int = 0) -> None:
    ad_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for layer_idx in range(len(model.model.layers)):
        for proj_name, mod in (
            ("mlp.gate_proj", model.model.layers[layer_idx].mlp.gate_proj),
            ("mlp.up_proj", model.model.layers[layer_idx].mlp.up_proj),
            ("mlp.down_proj", model.model.layers[layer_idx].mlp.down_proj),
        ):
            out_f, in_f = mod.weight.shape
            prefix = f"base_model.model.model.layers.{layer_idx}.{proj_name}"
            state[f"{prefix}.lora_A.weight"] = torch.randn((rank, in_f), generator=g) * scale_val
            state[f"{prefix}.lora_B.weight"] = torch.randn((out_f, rank), generator=g) * scale_val
    save_file(state, str(ad_dir / "adapter_model.safetensors"))
    (ad_dir / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": rank}), encoding="utf-8")


class TestPhaseCDiagnostics(unittest.TestCase):
    def test_compute_spectrum_stats_separates_constant_mean_shift_from_centered_pr(self) -> None:
        # Construct Δh(t) = huge constant mean vector along e_0 + isotropic 4-dim token-varying shift on e_1..e_4
        torch.manual_seed(0)
        d = 16
        t = 400
        mu_true = torch.zeros(d, dtype=torch.float64)
        mu_true[0] = 50.0
        noise = torch.zeros((t, d), dtype=torch.float64)
        for k in range(1, 5):
            # Exact orthogonal zero-mean unit-variance waves so centered PR == 4.0
            ang = torch.linspace(0, 2 * 3.1415926535 * k, t, dtype=torch.float64)
            noise[:, k] = torch.sin(ang) * 2.0
        noise = noise - noise.mean(dim=0, keepdim=True)
        dh = mu_true.unsqueeze(0) + noise
        spec = diag.compute_spectrum_stats(dh.T @ dh, dh.sum(dim=0), t, float(dh.pow(2).sum().item()))

        # Uncentered PR collapses near 1.0 because constant mean shift dominates, while centered PR recovers ~4.0!
        self.assertGreater(spec["mean_shift_energy_frac"], 0.99)
        self.assertLess(spec["uncentered"]["participation_ratio"], 1.05)
        self.assertGreater(spec["centered"]["participation_ratio"], 3.5)
        self.assertLess(spec["centered"]["participation_ratio"], 4.5)

    def test_stage_d1_centered_post_rmsnorm_and_exact_kl(self) -> None:
        model = _make_tiny_qwen(seed=17)
        items = [
            {"id": "q0", "prompt_ids": [5, 6, 7], "input_ids": [5, 6, 7, 8, 9, 10, 11], "labels": [-100, -100, -100, 8, 9, 10, 11], "gold": "5"},
            {"id": "q1", "prompt_ids": [12, 13, 14], "input_ids": [12, 13, 14, 15, 16, 17, 18], "labels": [-100, -100, -100, 15, 16, 17, 18], "gold": "5"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ad_off = root / "dense_offgrpo"
            ad_zero = root / "dense_zero"
            _write_fake_dense_adapter(ad_off, model, scale_val=0.12, seed=1)
            _write_fake_dense_adapter(ad_zero, model, scale_val=0.0, seed=2)

            res = diag.run_stage_d1_effective_rank(
                model,
                items,
                {"dense_offgrpo": ad_off, "dense_zero": ad_zero},
            )
            self.assertTrue(res["complete"])
            off = res["arms"]["dense_offgrpo"]
            self.assertGreater(off["kl_reverse_dense_to_base"], 0.0)
            self.assertGreater(off["kl_forward_base_to_dense"], 0.0)
            # Pool-matched beta_kl starting scale lives strictly in references, never greedy D1
            self.assertNotIn("beta_kl_analytical", off)
            self.assertGreaterEqual(off["pre_norm"]["radial_energy_frac"], 0.0)
            self.assertLessEqual(off["pre_norm"]["radial_energy_frac"], 1.0001)
            self.assertIn("centered", off["post_norm"])
            self.assertIn("uncentered", off["post_norm"])

            # Zero adapter must produce exactly 0 KL and 0 shift
            z = res["arms"]["dense_zero"]
            self.assertEqual(z["kl_reverse_dense_to_base"], 0.0)
            self.assertEqual(z["post_norm"]["uncentered"]["rms_norm"], 0.0)

    def test_stage_d2_step32_truncation_preserves_z_det_and_zero_at_k0(self) -> None:
        model = _make_tiny_qwen(seed=23)
        rm.install(model, rank=1, seed=42, mask_init=-1.0)
        # Put concentrated energy in 4 specific neurons across layers, small noise elsewhere
        with torch.no_grad():
            for l_idx, m in enumerate(rm.modules(model)):
                m.rewire_B_gate.normal_(0.0, 0.005)
                m.rewire_B_up.normal_(0.0, 0.005)
                m.rewire_B_gate[:2].fill_(0.6)
                m.rewire_B_up[:2].fill_(0.6)
                m.rewire_log_alpha.fill_(-1.2)  # matches step-32 pre-cliff state: all open, z_det ~ 0.178!

        items = [
            {"id": "q0", "prompt_ids": [5, 6, 7], "input_ids": [5, 6, 7, 8, 9, 10], "labels": [-100, -100, -100, 8, 9, 10], "gold": "5"},
            {"id": "q1", "prompt_ids": [12, 13, 14], "input_ids": [12, 13, 14, 15, 16, 17], "labels": [-100, -100, -100, 15, 16, 17], "gold": "5"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoint-32"
            ckpt_dir.mkdir()
            rewire_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "rewire_" in k}
            save_file(rewire_state, str(ckpt_dir / "rewire_state.safetensors"))

            res = diag.run_stage_d2_step32_truncation(
                model,
                _TinyTokenizer(),
                items,
                items,
                ckpt_dir,
                k_values=[0, 4, 16, "all"],
                batch_size=2,
                cap=6,
            )
            self.assertTrue(res["complete"])
            self.assertEqual(res["concentration"]["nonzero_z_det"], 64)
            # Top 4 neurons should carry the overwhelming majority of empirical write energy
            top4 = {(r["layer"], r["neuron"]) for r in res["concentration"]["top_64_neurons"][:4]}
            self.assertEqual(top4, {(0, 0), (0, 1), (1, 0), (1, 1)})
            # K=0 must give exact zero KL to base; K=4 must recover almost all of K=all's KL!
            sw = res["truncation_sweep"]
            self.assertEqual(sw["0"]["kl_reverse_to_base"], 0.0)
            self.assertGreater(sw["all"]["kl_reverse_to_base"], 0.0)
            self.assertGreater(sw["4"]["kl_reverse_to_base"], 0.7 * sw["all"]["kl_reverse_to_base"])

            # Verify strictly out-of-sample train-pool ranking path
            pool_win = [[{
                "id": "train:0",
                "input_ids": [3, 4, 5],
                "draws": [{"draw_index": 0, "generated_token_ids": [6, 7, 8]}],
            }]]
            pool_path = Path(tmp) / "windows.json"
            pool_path.write_text(json.dumps(pool_win), encoding="utf-8")
            rank_items = diag.load_rank_items_from_offline_pool(pool_path, max_prompts=4)
            res_oos = diag.run_stage_d2_step32_truncation(
                model,
                _TinyTokenizer(),
                items,
                items,
                ckpt_dir,
                rank_items=rank_items,
                k_values=[0, 4, "all"],
                batch_size=2,
                cap=6,
            )
            self.assertEqual(res_oos["concentration"]["ranking_source"], "out-of-sample-rank-pool")
            self.assertEqual(res_oos["concentration"]["ranking_items"], 1)


if __name__ == "__main__":
    unittest.main()
