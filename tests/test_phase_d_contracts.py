"""CPU-only contract & invariant tests for Phase D (SPEC.md §5)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pilot_eval import phase_d_common as pdc

LOCAL_GOLD_TRAIN = Path("/Users/prasadmahadik/spar/pilot1/artifacts/plans/pilot2-sft-fp32-l4-batch8-v1/training.items.json")
LOCAL_GOLD_VAL = Path("/Users/prasadmahadik/spar/pilot1/artifacts/validation/sparse-rewiring-ticket04-v1/validation.items.json")


def test_ce_decomp_additivity_and_ratio_suppression():
    tok_strs = ["Therefore", " ", "50", "/", "2", "=", " ", "25", "\n", "<<", "50", ">>", "25", "<|im_end|>"]
    tok_ids = list(range(len(tok_strs) - 1)) + [pdc.DEFAULT_IM_END_ID]
    tags = pdc.classify_response_tokens(tok_ids, tok_strs)

    rng = np.random.default_rng(7)
    problems = []
    for _ in range(8):
        # Make math_ops tiny so ratio suppression fires cleanly
        gd = []
        gs = []
        for t in tags:
            if t["fine"] == "math_ops":
                gd.append(0.001)
                gs.append(0.0005)
            elif t["fine"] == "syntax_markup":
                gd.append(float(rng.uniform(0.6, 0.9)))
                gs.append(float(rng.uniform(0.55, 0.85)))
            else:
                gd.append(float(rng.uniform(0.05, 0.15)))
                gs.append(float(rng.uniform(0.04, 0.14)))
        problems.append({"g_dense": gd, "g_sparse": gs, "tags": tags})

    res = pdc.aggregate_token_gains(problems, min_dense_contrib=0.005, n_bootstrap=500, seed=42)
    for view in ("coarse", "fine"):
        blk = res[view]
        assert blk["additivity_err_dense"] < 1e-6
        assert blk["additivity_err_sparse"] < 1e-6
        sum_cd = sum(v["delta_contrib_dense"] for v in blk["categories"].values())
        assert abs(sum_cd - blk["delta_total_dense"]) < 1e-5

    math_ops_row = res["fine"]["categories"]["math_ops"]
    assert math_ops_row["recovery"] is None
    assert math_ops_row["ratio_suppressed_reason"] is not None

    syn_row = res["fine"]["categories"]["syntax_markup"]
    assert syn_row["recovery"] is not None
    assert syn_row["recovery_ci95"] is not None
    assert syn_row["recovery_ci95"][0] <= syn_row["recovery"] <= syn_row["recovery_ci95"][1]


def test_token_taxonomy_partition_and_digit_roles():
    tok_strs = [
        "So", " ", "50", "/", "2", " =", " <<", "50", "/", "2", "=", "25", ">>", "25",
        " points", ".\n", "Therefore", " ", "\\", "boxed", "{", "25", "}", " and ", "\\", "times", "<|im_end|>",
    ]
    tok_ids = list(range(len(tok_strs) - 1)) + [pdc.DEFAULT_IM_END_ID]
    tags = pdc.classify_response_tokens(tok_ids, tok_strs)
    assert len(tags) == len(tok_strs)
    for t in tags:
        assert t["coarse"] in pdc.COARSE_CATEGORIES
        assert t["fine"] in pdc.FINE_CATEGORIES

    # Check post_equals_digit vs post_calc_copy_digit vs other_digit
    assert tags[11]["fine"] == "digits_only" and tags[11]["digit_role"] == "post_equals_digit"
    assert tags[13]["fine"] == "digits_only" and tags[13]["digit_role"] == "post_calc_copy_digit"
    assert tags[2]["fine"] == "digits_only" and tags[2]["digit_role"] == "other_digit"

    # Check discourse boundary tracking
    assert tags[0]["fine"] == "discourse_transitions"
    assert tags[16]["fine"] == "discourse_transitions"

    # Check occurrence tags for << and \
    assert tags[6]["occ_tag"] == "calc_open_1st"
    assert tags[18]["occ_tag"] == "backslash_1st"
    assert tags[24]["occ_tag"] == "backslash_repeat"


def test_clean_gold_all_640_real_problems():
    if LOCAL_GOLD_TRAIN.is_file() and LOCAL_GOLD_VAL.is_file():
        train_items = json.loads(LOCAL_GOLD_TRAIN.read_text(encoding="utf-8"))
        val_items = json.loads(LOCAL_GOLD_VAL.read_text(encoding="utf-8"))
        all_items = train_items + val_items
        assert len(all_items) == 640
    else:
        all_items = [
            {
                "id": "synthetic:0",
                "gold": "The bullseye is 50 points, so the third dart is 50/2 = <<50/2=25>>25 points.\n"
                        "Total is 50 + 25 = <<50+25=75>>75 points.\n#### 75",
            },
            {
                "id": "synthetic:1",
                "gold": "She spends $1,200 - $350 = <<1200-350=850>>850 dollars.\n#### 850",
            },
        ]

    failures = []
    for rec in all_items:
        raw = rec["gold"]
        expected = pdc.parse_gold_fraction(raw)
        for mode in ("nocalc", "plain"):
            cleaned = pdc.clean_gold_solution(raw, mode=mode, closing_template="\n\nFinal answer: {ans}")
            assert "<<" not in cleaned and ">>" not in cleaned, f"{rec['id']} leaked calc tag"
            if mode == "plain":
                assert "####" not in cleaned, f"{rec['id']} leaked ####"
            tm = pdc.extract_true_math_last_number(cleaned, capped=False)
            if tm["status"] != "valid" or tm["extracted"] != expected:
                failures.append((rec["id"], mode, str(expected), tm, cleaned[-120:]))

    assert not failures, f"Clean-Gold answer mismatches ({len(failures)}): {failures[:5]}"


def test_random_k_sampler_and_mann_whitney():
    rng = np.random.default_rng(123)
    down_norms = {
        L: rng.uniform(0.5, 2.0, size=500) for L in (2, 6, 12, 15, 25, 27)
    }
    ref_surv = [
        {"layer": 2, "idx": 10, "v_norm": float(down_norms[2][10])},
        {"layer": 6, "idx": 20, "v_norm": float(down_norms[6][20])},
        {"layer": 15, "idx": 30, "v_norm": float(down_norms[15][30])},
        {"layer": 15, "idx": 31, "v_norm": float(down_norms[15][31])},
        {"layer": 27, "idx": 40, "v_norm": float(down_norms[27][40])},
    ]
    exclude = {2: {10, 11}, 6: {20}, 15: {30, 31, 32}, 27: {40}}

    m1 = pdc.sample_random_k_mask(ref_surv, down_norms, exclude, tier="layer_matched", draw_seed=1000)
    m2 = pdc.sample_random_k_mask(ref_surv, down_norms, exclude, tier="layer_matched", draw_seed=1000)
    assert m1 == m2  # strictly deterministic
    assert m1["k_total"] == 5
    for L, idxs in m1["active_by_layer"].items():
        assert len(set(idxs) & exclude[L]) == 0

    m_norm = pdc.sample_random_k_mask(
        ref_surv, down_norms, exclude, tier="layer_norm_matched", draw_seed=2000, norm_tol=0.10
    )
    assert m_norm["k_total"] == 5
    assert 0.90 <= m_norm["realized_norm_ratio_min"] and m_norm["realized_norm_ratio_max"] <= 1.10
    for L, idxs in m_norm["active_by_layer"].items():
        assert len(set(idxs) & exclude[L]) == 0

    # Exact Mann-Whitney U: 2 vs 5 with complete separation -> one-sided 1/C(7,2) = 1/21 = 0.047619
    mw_2v5 = pdc.exact_mann_whitney_u_pvalue([93.5, 95.7], [60.0, 62.0, 65.0, 68.0, 70.0], alternative="greater")
    assert mw_2v5["method"] == "exact"
    assert abs(mw_2v5["p_value"] - (1.0 / 21.0)) < 1e-5

    # Exact Mann-Whitney U: 2 vs 8 with complete separation -> two-sided 2/C(10,2) = 2/45 = 0.044444 < 0.05
    mw_2v8 = pdc.exact_mann_whitney_u_pvalue(
        [93.5, 95.7], [55.0, 58.0, 60.0, 62.0, 65.0, 68.0, 70.0, 72.0], alternative="two-sided"
    )
    assert mw_2v8["method"] == "exact"
    assert abs(mw_2v8["p_value"] - (2.0 / 45.0)) < 1e-5
    assert mw_2v8["p_value"] < 0.05

    # Verify nearest_fallback_count is tracked separately from widened_count
    extreme_norms = {15: np.array([10.0] + [1.0] * 10, dtype=np.float64)}
    extreme_ref = [{"layer": 15, "idx": 0, "v_norm": 10.0}]
    m_fb = pdc.sample_random_k_mask(
        extreme_ref, extreme_norms, {15: {0}}, tier="layer_norm_matched", draw_seed=42, norm_tol=0.10, widened_norm_tol=0.15
    )
    assert m_fb["k_total"] == 1
    assert m_fb["widened_count"] == 1
    assert m_fb["nearest_fallback_count"] == 1


def test_subspace_alignment_to_l0_identities():
    rng = np.random.default_rng(7)
    d = 16
    # Layer 15: orthogonal basis vectors
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    down_l15 = np.zeros((d, 8), dtype=np.float64)
    down_l15[:, 0] = q[:, 0]
    down_l15[:, 1] = q[:, 1]
    down_l15[:, 2] = q[:, 2]
    down_l15[:, 3] = q[:, 3]
    # Exact 45-degree rotation of q[:, 0] toward q[:, 2]
    down_l15[:, 4] = (q[:, 0] + q[:, 2]) / np.sqrt(2.0)

    # Identity rotation matrix as trivial R-Lens Jacobian
    rlens_j = {15: np.eye(d, dtype=np.float64)}
    downs = {15: down_l15}

    l0 = [{"layer": 15, "idx": 0}, {"layer": 15, "idx": 1}]
    orth = [{"layer": 15, "idx": 2}, {"layer": 15, "idx": 3}]
    rot45 = [{"layer": 15, "idx": 4}]

    same = pdc.compute_subspace_alignment_to_l0(l0, l0, downs, rlens_j)
    assert abs(same["raw_cos_theta1"] - 1.0) < 1e-6
    assert abs(same["raw_cos_mean"] - 1.0) < 1e-6
    assert abs(same["raw_subspace_proj_l0_into_cand"] - 1.0) < 1e-6
    assert abs(same["rlens_cos_theta1"] - 1.0) < 1e-6
    assert abs(same["rlens_subspace_proj_l0_into_cand"] - 1.0) < 1e-6
    assert len(same["raw_cos_spectrum"]) == 2 and all(abs(x - 1.0) < 1e-6 for x in same["raw_cos_spectrum"])
    assert len(same["rlens_cos_spectrum"]) == 2 and all(abs(x - 1.0) < 1e-6 for x in same["rlens_cos_spectrum"])

    disjoint = pdc.compute_subspace_alignment_to_l0(orth, l0, downs, rlens_j)
    assert abs(disjoint["raw_cos_theta1"] - 0.0) < 1e-6
    assert abs(disjoint["raw_subspace_proj_l0_into_cand"] - 0.0) < 1e-6
    assert abs(disjoint["rlens_cos_theta1"] - 0.0) < 1e-6
    assert len(disjoint["raw_cos_spectrum"]) == 2

    r45 = pdc.compute_subspace_alignment_to_l0(rot45, l0, downs, rlens_j)
    assert abs(r45["raw_cos_theta1"] - np.cos(np.pi / 4.0)) < 1e-5
    assert len(r45["raw_cos_spectrum"]) == 1


def test_dual_scorer_zero_false_positives():
    records = [
        {"id": "q1", "gold": "75", "text": "The final score is **75**.", "capped": False, "tokens": 20},
        {"id": "q2", "gold": "240", "text": "Final answer: Honey saved $240 in 20 days. #### 240", "capped": False, "tokens": 25},
        {"id": "q3", "gold": "12", "text": "Therefore, the answer is \\(\\boxed{12}\\).", "capped": False, "tokens": 18},
        {"id": "q4", "gold": "99", "text": "Wrong answer is 42.", "capped": False, "tokens": 15},
    ]
    res = pdc.score_dual(records, strict_invariants=True, min_tokens_mean=10.0)
    assert res["v3_ok_tm_miss"] == 0
    assert res["true_math_correct"] == 3
    assert res["tokens_mean"] == pytest.approx(19.5)
    assert res["v3_correct"] <= res["true_math_correct"]
    assert res["collapsed_control"] is False
    assert res["invariant_failures"] == []


def test_score_dual_non_crashing_collapsed_flag():
    records = [
        {"id": f"q{i}", "gold": "1", "text": "1", "capped": False, "tokens": 2}
        for i in range(16)
    ]
    res = pdc.score_dual(records, strict_invariants=False, min_tokens_mean=10.0)
    assert res["collapsed_control"] is True
    assert any("collapsed_tokens_mean" in f for f in res["invariant_failures"])


def test_internal_dev_split_and_full_order_parity():
    pytest.importorskip("torch")
    from pilot_eval import sparse_rewiring_plan as sp
    from scripts import run_phase_d_random_k as s3

    items = [{"id": f"gsm8k:train:{i}", "input_ids": [1, 2], "labels": [-100, 2]} for i in range(512)]
    tr_a, dv_a = s3._carve_internal_dev_split(items, dev_size=64, seed=2026)
    tr_b, dv_b = s3._carve_internal_dev_split(items, dev_size=64, seed=2026)
    assert tr_a == tr_b and dv_a == dv_b
    assert len(tr_a) == 448 and len(dv_a) == 64
    tr_ids = {x["id"] for x in tr_a}
    dv_ids = {x["id"] for x in dv_a}
    assert tr_ids.isdisjoint(dv_ids)
    assert len(tr_ids | dv_ids) == 512

    all_ids = [x["id"] for x in items]
    ep1 = list(all_ids)
    batches = sp.full_order(all_ids, ep1, steps=128, examples_per_step=8, base_seed=42)
    flat_ep1 = [tid for b in batches[:64] for tid in b]
    flat_ep2 = [tid for b in batches[64:128] for tid in b]
    assert flat_ep1 == ep1
    assert flat_ep2 != ep1
    assert sorted(flat_ep2) == sorted(ep1)


def test_sealed_rewire_fp32_frozen_mask_and_reset():
    torch = pytest.importorskip("torch")
    from torch import nn
    from pilot_eval import rewire_module as rm

    class ToyMLP(nn.Module):
        def __init__(self, d=16, inter=32):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class ToyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = ToyMLP()

    class ToyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([ToyLayer(), ToyLayer()])

    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = ToyBackbone()

        def forward(self, x):
            for l in self.model.layers:
                x = x + l.mlp(x)
            return x

    torch.manual_seed(0)
    model = ToyModel().to(dtype=torch.float32)
    mods = rm.install(model, rank=1, seed=42, mask_init=1.0)

    # All base and rewire_* parameters stay strictly FP32
    for name, param in model.named_parameters():
        assert param.dtype == torch.float32, f"{name} is {param.dtype}, expected float32"

    # Step-0 zero-change (B = 0)
    x = torch.randn(2, 5, 16, dtype=torch.float32)
    with torch.no_grad():
        y_on = model(x)
        with pdc.rewire_off(model):
            y_off = model(x)
    assert torch.equal(y_on, y_off)

    # Frozen binary mask: log_alpha frozen, active B rows receive nonzero grad, inactive rows exact 0.0
    active = {0: [2, 7], 1: [5]}
    pdc.set_frozen_binary_mask(model, active)
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()

    for L, m in enumerate(mods):
        assert m.rewire_log_alpha.grad is None
        assert not m.rewire_log_alpha.requires_grad
        for part in ("gate", "up"):
            b_grad = getattr(m, f"rewire_B_{part}").grad
            assert b_grad is not None and b_grad.dtype == torch.float32
            assert float(b_grad[active[L]].abs().max().item()) > 0.0
            inactive = [j for j in range(32) if j not in active[L]]
            assert float(b_grad[inactive].abs().max().item()) == 0.0

    # Reset reads deterministically: A changes with new seed, B zeroes back out, step-0 exact equivalence holds
    a0_before = mods[0].rewire_A_gate.detach().clone()
    with torch.no_grad():
        mods[0].rewire_B_gate.fill_(1.0)
    pdc.reset_rewire_reads(model, seed=99)
    assert not torch.equal(mods[0].rewire_A_gate.detach(), a0_before)
    assert float(mods[0].rewire_B_gate.detach().abs().max().item()) == 0.0
    with torch.no_grad():
        y_reset_on = model(x)
        with pdc.rewire_off(model):
            y_reset_off = model(x)
    assert torch.equal(y_reset_on, y_reset_off)


def test_stage2c_freeze_step_no_cache_crash(tmp_path):
    """Regression test for Claude P0 finding: ce_before at freeze_step must not hit empty SharedMaskCache."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from torch import nn
    from pilot_eval import hard_concrete as hc
    from pilot_eval import rewire_module as rm
    from scripts import run_phase_d_clean_gold as s2

    class ToyMLP(nn.Module):
        def __init__(self, d=16, inter=32):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class ToyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = ToyMLP()

    class ToyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([ToyLayer(), ToyLayer()])

    class ToyLM(nn.Module):
        def __init__(self, vocab=32, d=16):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.model = ToyBackbone()
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, use_cache=False):
            x = self.embed(input_ids)
            for layer in self.model.layers:
                x = x + layer.mlp(x)
            return SimpleNamespace(logits=self.lm_head(x))

    torch.manual_seed(0)
    model = ToyLM().to(dtype=torch.float32)
    cache = hc.SharedMaskCache(seed=1042, group_size=2, device=torch.device("cpu"))
    mods = rm.install(model, rank=1, seed=42, mask_init=1.0, gate=cache.gate)

    synth_items = [
        {"id": f"s{i}", "input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]}
        for i in range(4)
    ]
    step_batches = [[0, 1, 2, 3]] * 4
    s_dir = tmp_path / "sparse_toy"

    res = s2._run_sparse_l0_loop(
        model, mods, cache, synth_items, synth_items[:2], step_batches, torch.device("cpu"),
        variant="toy", l0_lambda=1e-4, total_steps=4, freeze_step=2,
        read_lr=3e-3, mask_lr=0.1, warmup_steps=1, strict_fp32=True, s_dir=s_dir,
        model_dir="toy", batch_order_source="unit_test", seed=42,
    )
    assert (s_dir / "hardening.json").is_file()
    assert (s_dir / "rewire_state.safetensors").is_file()
    assert (s_dir / "steps.jsonl").is_file()
    assert (s_dir / "config.json").is_file()
    assert np.isfinite(res["hardening"]["val_ce_before_fp32"])
    assert np.isfinite(res["hardening"]["val_ce_after_fp32"])
    assert cache.frozen is True
    assert rm.modules(model)[0].gate == rm.default_gate


def test_forward_kl_fp64_no_false_negative_trip():
    """Regression test for Claude re-review P0: FP64 Forward KL must not trip >= -1e-7 on near-identical logits."""
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    for scale in (3.0, 15.0):
        t_logits = torch.randn(64, 151936, generator=gen, dtype=torch.float32) * scale
        exact_zero = pdc.forward_kl_fp64_from_logits(t_logits, t_logits)
        assert float(exact_zero.abs().max().item()) == 0.0
        for noise in (1e-4, 1e-2):
            s_logits = t_logits + torch.randn(64, 151936, generator=gen, dtype=torch.float32) * noise
            kl = pdc.forward_kl_fp64_from_logits(t_logits, s_logits)
            assert torch.all(torch.isfinite(kl))
            assert float(kl.min().item()) >= -1e-12
            assert float(kl.min().item()) >= -1e-7


def test_load_items_or_sequences(tmp_path):
    # Phase B shared_base_val128_stream.json stores items under "sequences"
    stream_p = tmp_path / "shared_base_val128_stream.json"
    stream_p.write_text(
        json.dumps({
            "base_ce_gold": {"val_ce": 0.5728},
            "sequences": [
                {"id": "q0", "input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            ],
        }),
        encoding="utf-8",
    )
    loaded = pdc.load_items_or_sequences(stream_p)
    assert len(loaded) == 1 and loaded[0]["id"] == "q0" and loaded[0]["input_ids"] == [1, 2, 3]

    # Cohort150 evaluation.items.json has prompt/gold/id without input_ids/labels
    c150_p = tmp_path / "evaluation.items.json"
    c150_p.write_text(json.dumps([{"id": "e0", "prompt": "Q?", "gold": "#### 42"}]), encoding="utf-8")
    c150_loaded = pdc.load_items_or_sequences(c150_p)
    assert len(c150_loaded) == 1 and c150_loaded[0]["prompt"] == "Q?" and "input_ids" not in c150_loaded[0]


def test_sealed_delta_ce_refs():
    pytest.importorskip("torch")
    from scripts import run_phase_d_ce_decomp as s1
    from scripts import run_phase_d_clean_gold as s2

    # Sealed val128 Dense ΔCE headroom: Gold = 0.5728 - 0.3951 = 0.1777; k2 = 0.3117 - 0.2660 = 0.0457
    assert s1.LOGGED_DENSE_CE_GAIN["gold"] == pytest.approx(0.1777, abs=1e-6)
    assert s1.LOGGED_DENSE_CE_GAIN["k2"] == pytest.approx(0.0457, abs=1e-6)
    assert s2.REF_GOLD_DELTA_CE == pytest.approx(0.1777, abs=1e-6)


def test_test1319_manifest_and_summary_contracts(tmp_path):
    from types import SimpleNamespace
    from scripts import run_phase_d_test1319_eval as t1319

    # Missing dense_k2 must fail fast unless --skip-dense-k2 is explicitly set
    bad_args = SimpleNamespace(
        dense_k2=str(tmp_path / "does_not_exist"),
        skip_dense_k2=False,
        dense_gold=str(tmp_path / "no_gold"),
        skip_dense_gold=False,
        include_layer_matched=False,
        include_gold=False,
    )
    with pytest.raises(FileNotFoundError, match="dense_k2"):
        t1319._build_manifest(bad_args)

    # --include-gold must fail fast if dense_gold is missing unless --skip-dense-gold is set
    bad_gold_args = SimpleNamespace(
        dense_k2=str(tmp_path / "does_not_exist"),
        skip_dense_k2=True,
        dense_gold=str(tmp_path / "no_gold"),
        skip_dense_gold=False,
        include_layer_matched=False,
        include_gold=True,
    )
    with pytest.raises(FileNotFoundError, match="dense_gold"):
        t1319._build_manifest(bad_gold_args)

    skip_args = SimpleNamespace(
        dense_k2=str(tmp_path / "does_not_exist"),
        skip_dense_k2=True,
        dense_gold=str(tmp_path / "no_gold"),
        skip_dense_gold=True,
        include_layer_matched=False,
        include_gold=False,
    )
    manifest = t1319._build_manifest(skip_args)
    assert [m["name"] for m in manifest] == [
        "base",
        "k2_reset_l0_s42",
        "k2_reset_l0_s43",
        *[f"k2_layer_norm_matched_m{i}" for i in range(8)],
    ]

    # Summarize synthetic outputs across BOTH k2 and gold, plus a stale n=2 smoke summary!
    models = [
        {"name": "base", "group": "ref"},
        {"name": "dense_k2", "group": "ref"},
        {"name": "dense_gold", "group": "ref"},
        {"name": "k2_reset_l0_s42", "group": "k2_reset_l0"},
        {"name": "k2_reset_l0_s43", "group": "k2_reset_l0"},
        {"name": "k2_layer_norm_matched_m0", "group": "k2_lnm"},
        {"name": "k2_layer_norm_matched_m1", "group": "k2_lnm"},
        {"name": "gold_reset_l0_s42", "group": "gold_reset_l0"},
        {"name": "gold_layer_norm_matched_m0", "group": "gold_lnm"},
    ]
    c150_ids = {"gsm8k:test:0", "gsm8k:test:1"}
    patterns = {
        "base": [1, 0, 1, 0],
        "dense_k2": [1, 1, 1, 0],
        "dense_gold": [1, 1, 0, 1],
        "k2_reset_l0_s42": [1, 1, 1, 1],
        "k2_reset_l0_s43": [1, 1, 1, 0],
        "k2_layer_norm_matched_m0": [1, 0, 1, 0],
        "k2_layer_norm_matched_m1": [1, 0, 0, 0],
        "gold_reset_l0_s42": [1, 1, 1, 1],
        # Stale smoke-run summary (n=2 instead of expected n=4) MUST be skipped cleanly, not crash!
        "gold_layer_norm_matched_m0": [1, 0],
    }
    for name, vec in patterns.items():
        d = tmp_path / name
        d.mkdir()
        pdc.write_json_atomic(
            d / "summary.json",
            {
                "n": len(vec),
                "true_math_correct": sum(vec),
                "true_math_acc": sum(vec) / len(vec),
                "v3_acc": sum(vec) / len(vec),
                "v3_ok_tm_miss": 0,
                "tokens_mean": 120.0,
                "capped": 0,
                "per_item": [
                    {
                        "id": f"gsm8k:test:{i}",
                        "true_math_correct": bool(v),
                        "v3_correct": bool(v),
                        "tokens": 120,
                    }
                    for i, v in enumerate(vec)
                ],
            },
        )
    out = t1319._summarize_group_stats(tmp_path, models, expected_n=4, cohort150_ids=c150_ids)
    assert "gold_layer_norm_matched_m0" in out["skipped_stale_summaries"]
    assert "gold_layer_norm_matched_m0" not in out["per_model"]

    # Strictly regime-matched comparisons: ZERO cross-regime dense comparisons!
    comps = out["comparisons"]
    assert "k2_reset_l0_vs_k2_lnm" in comps
    assert "k2_reset_l0_vs_dense_k2" in comps
    assert "k2_reset_l0_vs_dense_gold" not in comps
    assert "gold_reset_l0_vs_dense_gold" in comps
    assert "gold_reset_l0_vs_dense_k2" not in comps
    assert "dense_k2_vs_base" in comps and "mcnemar_exact_p_two_sided" in comps["dense_k2_vs_base"]
    assert "dense_gold_vs_base" in comps and "mcnemar_exact_p_two_sided" in comps["dense_gold_vs_base"]
    assert "exact_perm_p_two_sided" in comps["k2_reset_l0_vs_k2_lnm"]
    assert "paired_t_q_only" in comps["k2_reset_l0_vs_k2_lnm"]
    assert "stats_note" in out
    assert "k2_reset_l0_vs_k2_lnm" in out["comparisons_v3"]
    assert "k2_reset_l0_vs_k2_lnm" in out["fresh_unseen_comparisons_v3"]
    assert out["per_model"]["k2_reset_l0_s42"]["cohort150_overlap"]["n"] == 2
    assert out["per_model"]["k2_reset_l0_s42"]["fresh_unseen"]["n"] == 2

    # Resume guard: changing cap or missing config.json must invalidate resume even when n matches!
    m_dir = tmp_path / "resume_test"
    m_dir.mkdir()
    base_fp = {"model_dir": "toy"}
    id1 = t1319._build_model_identity(
        {"name": "base", "kind": "base", "group": "ref"},
        base_fp=base_fp, question_ids_sha256="abc", n_questions=2,
        prompt_template_sha256="tmpl", cap=2, eos_token_id=1, pad_token_id=0, batch_size=2,
    )
    id2 = t1319._build_model_identity(
        {"name": "base", "kind": "base", "group": "ref"},
        base_fp=base_fp, question_ids_sha256="abc", n_questions=2,
        prompt_template_sha256="tmpl", cap=5, eos_token_id=1, pad_token_id=0, batch_size=2,
    )
    sha1, sha2 = t1319._sha256_json(id1), t1319._sha256_json(id2)
    assert sha1 != sha2

    (m_dir / "responses.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    pdc.write_json_atomic(m_dir / "summary.json", {"n": 2, "per_item": [{}, {}], "identity_sha256": sha1})
    pdc.write_json_atomic(m_dir / "complete.json", {"complete": True, "n": 2, "identity_sha256": sha1})
    # Missing config.json -> must NOT skip
    assert t1319._check_resume_match(m_dir, sha1, 2)[0] is False
    # Matching config + summary + complete -> MUST skip
    pdc.write_json_atomic(m_dir / "config.json", {"identity": id1, "identity_sha256": sha1})
    assert t1319._check_resume_match(m_dir, sha1, 2)[0] is True
    # Changed cap (sha2 != sha1) -> must NOT skip!
    assert t1319._check_resume_match(m_dir, sha2, 2)[0] is False
    # P1-1: Interrupted re-run (config updated to sha2, but summary/complete still sha1) -> must NOT skip!
    pdc.write_json_atomic(m_dir / "config.json", {"identity": id2, "identity_sha256": sha2})
    assert t1319._check_resume_match(m_dir, sha2, 2)[0] is False
    # P1-1: drift_abort in summary.json -> must NEVER skip even if hashes match!
    pdc.write_json_atomic(m_dir / "config.json", {"identity": id1, "identity_sha256": sha1})
    pdc.write_json_atomic(
        m_dir / "summary.json",
        {"n": 2, "per_item": [{}, {}], "identity_sha256": sha1, "stage3_c150_parity": {"status": "drift_abort"}},
    )
    assert t1319._check_resume_match(m_dir, sha1, 2)[0] is False


def test_test1319_restore_rewire_and_lora_overlay(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from pilot_eval import rewire_module as rm
    from scripts import run_phase_b_causal_suite as pb
    from scripts import run_phase_d_test1319_eval as t1319

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(cfg).eval()
    ref = Qwen2ForCausalLM(cfg).eval()
    ref.load_state_dict(model.state_dict())
    rm.install(model, rank=1, seed=42, mask_init=1.0)

    # Save valid rewire checkpoint
    active = {0: [1, 3], 1: [5]}
    pdc.set_frozen_binary_mask(model, active)
    with torch.no_grad():
        for m in rm.modules(model):
            m.rewire_A_gate.normal_(0, 0.25)
            m.rewire_B_gate.normal_(0, 0.25)
            m.rewire_A_up.normal_(0, 0.25)
            m.rewire_B_up.normal_(0, 0.25)
    x = torch.tensor([[2, 5, 6, 7]])
    with torch.no_grad():
        logits_orig = model(input_ids=x, use_cache=False).logits.clone()
    snap = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if "rewire_" in k}
    st_p = tmp_path / "final_rewire_state.safetensors"
    cfg_p = tmp_path / "config.json"
    save_file(snap, str(st_p))
    cfg_p.write_text(json.dumps({"active_by_layer": active}), encoding="utf-8")

    # Mutate weights & mask, then restore and assert bit-for-bit equality
    pdc.set_frozen_binary_mask(model, {0: [10], 1: [12]})
    pdc.reset_rewire_reads(model, seed=99)
    copied = t1319._restore_exact_rewire(model, st_p, cfg_p, torch.device("cpu"))
    assert copied == 4 * len(rm.modules(model))
    with torch.no_grad():
        logits_restored = model(input_ids=x, use_cache=False).logits.clone()
    assert torch.equal(logits_orig, logits_restored)

    # Mask mismatch between safetensors and config.json MUST raise ValueError
    bad_cfg = tmp_path / "bad_config.json"
    bad_cfg.write_text(json.dumps({"active_by_layer": {0: [2], 1: [5]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="rewire_log_alpha mask differs"):
        t1319._restore_exact_rewire(model, st_p, bad_cfg, torch.device("cpu"))

    # Missing read tensor MUST raise RuntimeError
    bad_snap = {k: v for k, v in snap.items() if not k.endswith("0.mlp.rewire_A_gate")}
    bad_st = tmp_path / "missing_tensor.safetensors"
    save_file(bad_snap, str(bad_st))
    with pytest.raises(RuntimeError, match="copied"):
        t1319._restore_exact_rewire(model, bad_st, cfg_p, torch.device("cpu"))

    # dense_lora_overlay under rm.off(model) must match merged LoRA weights and restore cleanly
    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
    A_g = torch.randn(2, 16)
    B_g = torch.randn(32, 2) * 0.5
    save_file(
        {
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": A_g,
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": B_g,
        },
        str(lora_dir / "adapter_model.safetensors"),
    )
    with torch.no_grad():
        ref.model.layers[0].mlp.gate_proj.weight.add_(2.0 * (B_g @ A_g))
        logits_merged = ref(input_ids=x, use_cache=False).logits
        with rm.off(model):
            with pb.dense_lora_overlay(model, lora_dir):
                logits_ov = model(input_ids=x, use_cache=False).logits
    assert (logits_merged - logits_ov).abs().max().item() < 1e-5


def test_analyze_test1319_behavior_dag_and_exp_abc(tmp_path):
    from scripts import analyze_test1319_behavior as ab

    # 1. DAG depth & calculator annotation features
    q_chain = "Alice has $20 and gets 25% more, then splits it equally."
    a_chain = "20*25/100 = <<20*25/100=5>>5. 20+5 = <<20+5=25>>25. 25/5 = <<25/5=5>>5.\n#### 5"
    f_chain = ab.extract_question_features(0, q_chain, a_chain)
    assert f_chain["calculator_tags"] == 3
    assert f_chain["dep_depth"] == 3  # 5 -> 25 -> 5
    assert f_chain["question_dollar_sign"] and f_chain["question_percent_marker"] and f_chain["has_div"]
    assert f_chain["tagged_binary_ops"] >= 4

    q_flat = "Two apples and three oranges."
    a_flat = "A = <<2+3=5>>5. B = <<4*6=24>>24.\n#### 29"
    f_flat = ab.extract_question_features(1, q_flat, a_flat)
    assert f_flat["calculator_tags"] == 2
    assert f_flat["dep_depth"] == 1  # independent parallel expressions

    # P1-3: Subtraction & leading-dot decimal DAG dependency (25-5 must link to prior RHS=5, not -5!)
    a_sub = "First <<2+3=5>>5, then <<25-5=20>>20, then <<20*.5=10>>10.\n#### 10"
    assert ab.compute_dag_dependency_depth(a_sub) == 3

    # P2-2: Style-normalized intermediate arithmetic ops ($, commas, \times)
    norm_latex = ab._normalize_text_for_ops("Cost is $1,200 + $300 and 5 \\times $3")
    ops_found = {f"{ab._norm_num_str(a)}{op}{ab._norm_num_str(b)}" for a, op, b in ab.EQ_EXPR_RE.findall(norm_latex)}
    assert "1200+300" in ops_found and "5*3" in ops_found

    # 2. Exp A + B + C end-to-end on synthetic 8-question fixture
    qids = [f"q{i}" for i in range(8)]
    feats = {
        qids[i]: (ab.extract_question_features(i, q_flat, a_flat) if i < 4 else ab.extract_question_features(i, q_chain, a_chain))
        for i in range(8)
    }
    def _rec(i: int, ans: int, tok: int) -> dict:
        return {"id": qids[i], "tm": int(ans == 10), "extracted": str(ans), "tokens": tok, "ops_set": {"2+3=5"}}

    base_recs = {qids[i]: _rec(i, 10 if i % 2 == 0 else 99, 100) for i in range(8)}
    dense_recs = {qids[i]: _rec(i, 10 if i < 6 else 77, 120) for i in range(8)}
    l0_recs = {qids[i]: _rec(i, 10 if i < 6 else 77, 118) for i in range(8)}
    rnd_recs = {qids[i]: _rec(i, 10 if i < 6 else 88, 118) for i in range(8)}

    exp_a = ab.compute_exp_a_transitions(qids, base_recs, dense_recs)
    assert exp_a["both_correct"] + exp_a["regressions"] + exp_a["fixes"] + exp_a["both_wrong"] == 8
    exp_b = ab.compute_exp_b_subgroups(qids, feats, base_recs, dense_recs)
    assert "4c_sequential_dag_depth" in exp_b["slices"]
    assert "joint_lpm_hc1" in exp_b
    assert "interactions_bh_fdr" in exp_b
    c_l0 = ab.compute_exp_c_fidelity(qids, base_recs, dense_recs, l0_recs)
    c_rnd = ab.compute_exp_c_fidelity(qids, base_recs, dense_recs, rnd_recs)
    assert c_l0["exact_wrong_answer_agree_on_dense_changed"] == 1.0
    assert c_rnd["exact_wrong_answer_agree_on_dense_changed"] == 0.0
