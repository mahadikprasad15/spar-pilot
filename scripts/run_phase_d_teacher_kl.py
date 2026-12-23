#!/usr/bin/env python3
"""Astra Experiment 1 (~5 min A100, zero training): Exact FP64 Teacher Forward-KL Recovery
across ALL existing Sparse SFT & Sparse GRPO models on identical held-out val128 contexts.

Tests Astra's #1 methodological critique:
  In SFT we reported CE recovery (90-96%), whereas in GRPO distill-r2 we reported teacher
  Forward-KL recovery (41.6%). Here we compute exact full-vocab FP64 Forward KL
      R_KL = 1 - D_KL(pi_Dense || pi_Sparse) / D_KL(pi_Dense || pi_Base)
  on BOTH:
    1. The shared untuned-base val128 rollout stream (identical prefixes & tokens across all 4 regimes!)
    2. Each regime's own held-out val128 target stream (val128_gold, clean_gold_plain, val128_k2)

Also audits distill-r2's checkpoint-288 (pre-freeze) vs checkpoint-320 (post-freeze) when present:
  - stochastic pre-freeze (averaged across N=8 Hard-Concrete mask draws)
  - deterministic pre-freeze (z_det)
  - immediate binary post-freeze (freeze_log_alpha, before polishing)
  - final polished binary (checkpoint-320)
  - exact L0 penalty (lambda * sum P(z>0)) & log_alpha quantiles at step 288
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402


def _eval_teacher_kl_pair(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    dense_dir: str | Path,
    sparse_loaders: Sequence[tuple[str, Any]],
    device: Any,
) -> dict[str, Any]:
    """Compute exact token-weighted FP64 D_KL(pi_D || pi_0) and D_KL(pi_D || pi_S) on ``items``."""
    import torch
    import torch.nn.functional as F
    from pilot_eval import rewire_module as rm
    from scripts import run_phase_b_causal_suite as pb

    model.eval()
    # Stream per problem so we never store [128, T, 151936] FP64 tensors in RAM/VRAM:
    # First cache teacher log-probs? No, 128 x 250 x 151936 float32 = 19 GB; better: compute per-item
    # sequentially OR load dense once per problem! Wait: dense_lora_overlay is fast (~1ms hook install),
    # OR even cleaner: run 1 problem at a time? Wait: swapping sparse weights per problem is slow,
    # while caching teacher probs in CPU fp16/bf16? No, exact FP64 needs FP32 logits.
    # Chunk by 16 problems at a time (~2.4 GB CPU RAM in float32) -> only 8 swaps total and ZERO OOM!
    chunk_sz = 16
    kl_base_sum = 0.0
    tot_tok = 0
    kl_sp_sums = {name: 0.0 for name, _ in sparse_loaders}
    min_kl_seen = {name: 0.0 for name, _ in sparse_loaders}
    min_kl_base = 0.0

    with torch.no_grad():
        for start in range(0, len(items), chunk_sz):
            chunk = items[start : start + chunk_sz]
            # 1. Teacher FP32 logits for this chunk (kept on CPU)
            t_logits_list = []
            sup_lists = []
            with rm.off(model):
                with pb.dense_lora_overlay(model, dense_dir):
                    for it in chunk:
                        inp = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
                        sup_pos = [i for i, v in enumerate(it["labels"]) if int(v) != -100 and i >= 1]
                        pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
                        tl = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos).cpu()
                        t_logits_list.append(tl)
                        sup_lists.append(sup_pos)
                        tot_tok += len(sup_pos)

                # 2. Untuned base KL(P_D || P_0) in exact FP64
                for it, tl, sup_pos in zip(chunk, t_logits_list, sup_lists):
                    inp = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
                    pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
                    bl = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos).cpu()
                    kb = pdc.forward_kl_fp64_from_logits(tl, bl)
                    min_kl_base = min(min_kl_base, float(kb.min().item()))
                    kl_base_sum += float(kb.sum().item())

            # 3. Each sparse student on this chunk
            for name, loader_fn in sparse_loaders:
                loader_fn(model)
                for it, tl, sup_pos in zip(chunk, t_logits_list, sup_lists):
                    inp = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
                    pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
                    sl = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos).cpu()
                    ks = pdc.forward_kl_fp64_from_logits(tl, sl)
                    min_kl_seen[name] = min(min_kl_seen[name], float(ks.min().item()))
                    kl_sp_sums[name] += float(ks.sum().item())

            del t_logits_list
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    kl_base = kl_base_sum / max(tot_tok, 1)
    students: dict[str, Any] = {}
    for name, _ in sparse_loaders:
        kl_s = kl_sp_sums[name] / max(tot_tok, 1)
        rec = 1.0 - (kl_s / max(kl_base, 1e-12))
        students[name] = {
            "kl_dense_to_sparse": round(kl_s, 6),
            "kl_recovery": round(rec, 6),
            "kl_recovery_pct": round(100.0 * rec, 2),
            "min_token_kl": min_kl_seen[name],
        }
    return {
        "n_problems": len(items),
        "total_tokens": int(tot_tok),
        "kl_dense_to_base": round(kl_base, 6),
        "min_token_kl_base": min_kl_base,
        "students": students,
    }


def _load_rewire_state(model: Any, ckpt_path: str | Path, device: Any, *, mode: str = "deterministic", draw_seed: int | None = None) -> None:
    import torch
    from safetensors.torch import load_file
    from pilot_eval import hard_concrete as hc
    from pilot_eval import rewire_module as rm

    p = Path(ckpt_path)
    st = p / "rewire_state.safetensors" if p.is_dir() else p
    sd = load_file(str(st))
    mods = rm.modules(model)
    for m in mods:
        m.enabled = True
    rm.set_gate(model, None)
    params = {k: v for k, v in model.named_parameters() if "rewire_" in k}
    with torch.no_grad():
        for k, param in params.items():
            param.copy_(sd[k].to(device=device, dtype=param.dtype))
    if mode == "binary_freeze":
        for m in mods:
            hc.freeze_log_alpha(m.rewire_log_alpha)
    elif mode == "stochastic":
        assert draw_seed is not None
        gen = torch.Generator(device="cpu").manual_seed(int(draw_seed))
        # Pre-draw fixed u per layer for this draw_seed
        u_by_layer = {
            int(m.layer): torch.empty(m.rewire_log_alpha.shape, dtype=torch.float32).uniform_(hc.U_EPS, 1.0 - hc.U_EPS, generator=gen).to(device)
            for m in mods
        }
        rm.set_gate(model, lambda layer, la, ub=u_by_layer: hc.sample_gate_from_u(la, ub[int(layer)]))


def _audit_ckpt_l0(ckpt_path: str | Path, l0_lambda: float = 2.24e-4) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file
    from pilot_eval import hard_concrete as hc

    p = Path(ckpt_path)
    st = p / "rewire_state.safetensors" if p.is_dir() else p
    sd = load_file(str(st))
    las = [v.float().cpu() for k, v in sorted(sd.items()) if k.endswith("rewire_log_alpha")]
    all_la = torch.cat(las, dim=0)
    probs = hc.expected_active_probs(all_la)
    z_det = hc.deterministic_gate(all_la)
    exp_act = float(probs.sum().item())
    det_act = int((z_det > 0.0).sum().item())
    qs = np.quantile(all_la.numpy(), [0.01, 0.10, 0.50, 0.90, 0.99, 0.999, 0.9999]).tolist()
    return {
        "n_neurons": int(all_la.numel()),
        "expected_active": round(exp_act, 3),
        "deterministic_active": det_act,
        "gt_minus4": int((all_la > -4.0).sum().item()),
        "gt_minus5": int((all_la > -5.0).sum().item()),
        "l0_lambda": l0_lambda,
        "l0_penalty_scalar": round(l0_lambda * exp_act, 6),
        "log_alpha_quantiles_p01_p10_p50_p90_p99_p999_p9999": [round(x, 4) for x in qs],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Astra Exp 1: Teacher Forward-KL recovery across Gold, Clean-Gold, k=2, and GRPO")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--config", default="/workspace/neuron-audit/phase-d-paths.json")
    ap.add_argument("--stage2-dir", default="/workspace/neuron-audit/c-attribution/phase-d/stage2_clean_gold")
    ap.add_argument("--out-json", default="/workspace/neuron-audit/c-attribution/phase-d/teacher_kl_exp1.json")
    ap.add_argument("--stochastic-draws", type=int, default=8)
    ap.add_argument("--hf-repo", default="Prasadmahadik/spar-sparse-rewiring-artifacts")
    ap.add_argument("--skip-hf-upload", action="store_true")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    pdc.preflight_check({"model_dir": args.model_dir}, require_peft=False, allow_transformers_v5=args.allow_transformers_v5)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from pilot_eval import rewire_module as rm
    from scripts import run_phase_d_ce_decomp as s1

    cfg = s1.build_default_config(args.model_dir, "/workspace/neuron-audit/c-attribution")
    if args.config and Path(args.config).is_file():
        ov = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in ov.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v

    pdc.set_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.eval()
    rm.install(model, rank=1)

    t0 = time.perf_counter()
    shared_stream = pdc.load_items_or_sequences(cfg["shared_base_stream"])
    val_gold = pdc.load_items_or_sequences(cfg["val128_gold_items"])
    val_k2 = pdc.load_items_or_sequences(cfg["val128_k2_targets"])

    results: dict[str, Any] = {"env": pdc.runtime_env_info("strict_fp32"), "regimes": {}}

    # 1. Gold SFT (s42, s43) on BOTH shared base stream AND own val128_gold targets
    gold_loaders = [
        ("gold_r1_s42", lambda m, p=cfg["sparse_arms"]["gold_r1_s42"]["ckpt_dir"]: _load_rewire_state(m, p, device)),
        ("gold_r1_s43", lambda m, p=cfg["sparse_arms"]["gold_r1_s43"]["ckpt_dir"]: _load_rewire_state(m, p, device)),
    ]
    results["regimes"]["gold_on_shared_base"] = _eval_teacher_kl_pair(
        model, shared_stream, cfg["dense_adapters"]["dense_gold"], gold_loaders, device
    )
    results["regimes"]["gold_on_own_val128"] = _eval_teacher_kl_pair(
        model, val_gold, cfg["dense_adapters"]["dense_gold"], gold_loaders, device
    )

    # 2. Sampling k=2 (s42, s43) on BOTH shared base stream AND own val128_k2 targets
    k2_loaders = [
        ("k2_r1_s42", lambda m, p=cfg["sparse_arms"]["k2_r1_s42"]["ckpt_dir"]: _load_rewire_state(m, p, device)),
        ("k2_r1_s43", lambda m, p=cfg["sparse_arms"]["k2_r1_s43"]["ckpt_dir"]: _load_rewire_state(m, p, device)),
    ]
    results["regimes"]["k2_on_shared_base"] = _eval_teacher_kl_pair(
        model, shared_stream, cfg["dense_adapters"]["dense_k2"], k2_loaders, device
    )
    results["regimes"]["k2_on_own_val128"] = _eval_teacher_kl_pair(
        model, val_k2, cfg["dense_adapters"]["dense_k2"], k2_loaders, device
    )

    # 3. Clean-Gold Plain (Stage 2c dense_plain/checkpoints/checkpoint-64 + sparse_plain/rewire_state.safetensors)
    s2_dir = Path(args.stage2_dir)
    cg_dense = s2_dir / "dense_plain" / "checkpoints" / "checkpoint-64"
    cg_sparse = s2_dir / "sparse_plain" / "rewire_state.safetensors"
    if (cg_dense / "adapter_model.safetensors").is_file() and cg_sparse.is_file():
        cg_loaders = [("clean_gold_plain_8n", lambda m, p=cg_sparse: _load_rewire_state(m, p, device))]
        results["regimes"]["clean_gold_plain_on_shared_base"] = _eval_teacher_kl_pair(
            model, shared_stream, cg_dense, cg_loaders, device
        )
        # Reconstruct Clean-Gold val128 with winning template from Stage 2a data_gate.json
        s2a_p = s2_dir / "data_gate.json"
        tmpl = "\nTherefore, the answer is {ans}."
        if s2a_p.is_file():
            tmpl = json.loads(s2a_p.read_text(encoding="utf-8")).get("selected_plain_closing", tmpl)
        val_clean_plain = pdc.build_clean_gold_items(val_gold, tok, mode="plain", closing_template=tmpl)
        results["regimes"]["clean_gold_plain_on_own_val128"] = _eval_teacher_kl_pair(
            model, val_clean_plain, cg_dense, cg_loaders, device
        )
    else:
        print(f"[WARN] Clean-Gold Plain checkpoints not found at {cg_dense} / {cg_sparse}; skipping clean_gold_plain")

    # 4. Offline GRPO distill-r2 (ckpt-320 final + ckpt-288 pre-freeze stochastic / det / immediate binary!)
    d2_ckpt320 = Path(cfg["distill_r2_ckpt"])
    d2_ckpt288 = d2_ckpt320.parent / "checkpoint-288"
    grpo_loaders: list[tuple[str, Any]] = [
        ("distill_r2_ckpt320_final_4n", lambda m, p=d2_ckpt320: _load_rewire_state(m, p, device, mode="deterministic")),
    ]
    if (d2_ckpt288 / "rewire_state.safetensors").is_file():
        results["distill_r2_ckpt288_l0_audit"] = _audit_ckpt_l0(d2_ckpt288, l0_lambda=2.24e-4)
        grpo_loaders.extend([
            ("distill_r2_ckpt288_det_prefreeze", lambda m, p=d2_ckpt288: _load_rewire_state(m, p, device, mode="deterministic")),
            ("distill_r2_ckpt288_imm_binary_freeze", lambda m, p=d2_ckpt288: _load_rewire_state(m, p, device, mode="binary_freeze")),
        ])
        for ds in range(args.stochastic_draws):
            grpo_loaders.append((
                f"distill_r2_ckpt288_stoch_d{ds}",
                lambda m, p=d2_ckpt288, s=1000 + ds: _load_rewire_state(m, p, device, mode="stochastic", draw_seed=s),
            ))
    else:
        print(f"[WARN] distill-r2 pre-freeze checkpoint-288 not found at {d2_ckpt288}; running ckpt-320 only")
    grpo_res = _eval_teacher_kl_pair(
        model, shared_stream, cfg["dense_adapters"]["dense_offgrpo"], grpo_loaders, device
    )
    # Summarize stochastic draw mean/std cleanly
    stoch_recs = [v["kl_recovery_pct"] for k, v in grpo_res["students"].items() if k.startswith("distill_r2_ckpt288_stoch_d")]
    if stoch_recs:
        grpo_res["ckpt288_stochastic_mean_kl_recovery_pct"] = round(float(np.mean(stoch_recs)), 2)
        grpo_res["ckpt288_stochastic_std_kl_recovery_pct"] = round(float(np.std(stoch_recs, ddof=1)) if len(stoch_recs) > 1 else 0.0, 2)
    results["regimes"]["offgrpo_distill_r2_on_shared_base"] = grpo_res

    results["wall_sec"] = round(time.perf_counter() - t0, 1)
    pdc.write_json_atomic(args.out_json, results)

    if not args.skip_hf_upload:
        hf_token = os.environ.get("HF_TOKEN") or None
        try:
            from huggingface_hub import HfApi
            HfApi(token=hf_token).upload_file(
                path_or_fileobj=str(args.out_json),
                path_in_repo=f"phase-d/{Path(args.out_json).name}",
                repo_id=args.hf_repo,
                repo_type="dataset",
                commit_message="Upload Phase D Astra Exp 1 Teacher Forward-KL recovery",
            )
            print(f"[HF] Uploaded {args.out_json} -> hf://{args.hf_repo}/phase-d/{Path(args.out_json).name}")
        except Exception as exc:
            print(f"[HF WARN] Upload skipped/failed: {exc}")

    print(f"\n=== ASTRA EXP 1: TEACHER FORWARD-KL RECOVERY (wall={results['wall_sec']}s) ===")
    for rname, block in results["regimes"].items():
        print(f"\n[{rname}] D_KL(Dense || Base) = {block['kl_dense_to_base']:.6f} ({block['total_tokens']} tok)")
        for sname, st in block["students"].items():
            if not sname.startswith("distill_r2_ckpt288_stoch_d"):
                print(f"  {sname:38s} | KL_sparse={st['kl_dense_to_sparse']:.6f} | R_KL={st['kl_recovery_pct']:6.2f}%")
        if "ckpt288_stochastic_mean_kl_recovery_pct" in block:
            print(
                f"  {'distill_r2_ckpt288_stoch_mean(8)':38s} | "
                f"R_KL={block['ckpt288_stochastic_mean_kl_recovery_pct']:6.2f}% ± {block['ckpt288_stochastic_std_kl_recovery_pct']:.2f}%"
            )
    if "distill_r2_ckpt288_l0_audit" in results:
        print("\n[ckpt-288 L0 audit]", json.dumps(results["distill_r2_ckpt288_l0_audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
