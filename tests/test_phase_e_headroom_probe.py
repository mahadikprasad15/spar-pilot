"""Unit & contract tests for Phase E Step 0 headroom & rollout-yield probe."""
from __future__ import annotations

import pytest


def test_unbiased_pass_at_k_and_rollout_yield():
    from scripts import run_phase_e_headroom_probe as pe

    assert pe.unbiased_pass_at_k(8, 0, 1) == 0.0
    assert pe.unbiased_pass_at_k(8, 8, 1) == 1.0
    assert pe.unbiased_pass_at_k(8, 1, 1) == pytest.approx(1 / 8)
    assert pe.unbiased_pass_at_k(8, 1, 8) == 1.0
    assert pe.unbiased_pass_at_k(8, 2, 2) == pytest.approx(1.0 - (6 * 5) / (8 * 7))

    # 4 prompts: 0/8, 2/8, 6/8, 8/8 -> 1 all_wrong, 2 mixed, 1 saturated
    res = pe.summarize_rollout_yield([0, 2, 6, 8], 8, [120, 140], [200, 220])
    assert res["all_wrong_0_of_G"] == 1
    assert res["mixed_reward_1_to_Gm1"] == 2
    assert res["saturated_G_of_G"] == 1
    assert res["mixed_reward_pct"] == 50.0
    assert res["pass_at_1"] == pytest.approx(0.5)
    assert res["pass_at_8"] == pytest.approx(0.75)


def test_math500_boxed_extraction_and_equivalence():
    from scripts import run_phase_e_headroom_probe as pe

    # Nested braces inside \boxed{\frac{3}{4}}
    assert pe.extract_last_boxed("First \\boxed{1}, then final \\boxed{\\frac{3}{4}}.") == "\\frac{3}{4}"
    ok, pred = pe.math500_answers_match("Thus \\boxed{\\dfrac{3}{4}}.", "0.75")
    assert ok is True and pred == "\\dfrac{3}{4}"
    ok2, _ = pe.math500_answers_match("Final \\boxed{-\\frac{1}{2}}.", "-1/2")
    assert ok2 is True
    ok3, _ = pe.math500_answers_match("Final \\boxed{(1, 2)}.", "(1,2)")
    assert ok3 is True
    ok4, _ = pe.math500_answers_match("Final \\boxed{1,200}.", "1200")
    assert ok4 is True
    # Capped response must always be marked incorrect
    ok_cap, _ = pe.math500_answers_match("\\boxed{42}", "42", capped=True)
    assert ok_cap is False


def test_prompt_rendering_and_stop_token_collection():
    from scripts import run_phase_e_headroom_probe as pe

    class _FakeTok:
        eos_token_id = 128001
        unk_token_id = -1

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            assert msgs[0]["role"] == "system" and msgs[0]["content"] == pe.DEFAULT_SYSTEM_PROMPT
            return f"<sys>{msgs[0]['content']}</sys><usr>{msgs[1]['content']}</usr><asst>"

        def convert_tokens_to_ids(self, tok):
            return {"<|eot_id|>": 128009, "<|end_of_text|>": 128001}.get(tok, -1)

    p = pe.render_chat_prompt(_FakeTok(), "Solve 2+2")
    assert "You are a helpful assistant." in p and "Solve 2+2" in p
    assert pe.collect_stop_token_ids(_FakeTok()) == [128001, 128009]


def test_gsm8k_subgroup_headroom_partition():
    from scripts import analyze_test1319_behavior as ab
    from scripts import run_phase_e_headroom_probe as pe

    f0 = ab.extract_question_features(0, "Alice has $10 and 20% off.", "10*20/100=<<10*20/100=2>>2. <<10-2=8>>8.\n#### 8")
    f1 = ab.extract_question_features(1, "Multi-step chain.", "<<1+1=2>>2 <<2+1=3>>3 <<3+1=4>>4 <<4+1=5>>5 <<5+1=6>>6.\n#### 6")
    feats = {"gsm8k:test:0": f0, "gsm8k:test:1": f1}
    recs = [
        {"id": "gsm8k:test:0", "true_math_correct": True, "tokens": 100},
        {"id": "gsm8k:test:1", "true_math_correct": False, "tokens": 200},
    ]
    sub = pe.summarize_gsm8k_subgroups(recs, feats)
    assert sub["steps_le_4"]["n"] == 1 and sub["steps_le_4"]["true_math_acc"] == 1.0
    assert sub["steps_5_plus"]["n"] == 1 and sub["steps_5_plus"]["headroom_pp"] == 100.0
    assert sub["depth_5_plus"]["n"] == 1
    assert sub["pct_yes"]["n"] == 1 and sub["dollar_yes"]["n"] == 1


def test_verify_lens_pt_file(tmp_path):
    torch = pytest.importorskip("torch")
    from scripts import run_phase_e_headroom_probe as pe

    ok_p = tmp_path / "good_rlens.pt"
    torch.save({"layer_0": torch.randn(8, 8), "layer_1": torch.randn(8, 8)}, ok_p)
    info = pe.verify_lens_pt_file(ok_p)
    assert info["n_tensors"] == 2 and info["nonfinite_tensors"] == 0

    bad_p = tmp_path / "nan_rlens.pt"
    bad_t = torch.zeros(4, 4)
    bad_t[0, 0] = float("nan")
    torch.save({"layer_0": bad_t}, bad_p)
    with pytest.raises(RuntimeError, match="Lens verification FAILED"):
        pe.verify_lens_pt_file(bad_p)
