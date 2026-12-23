#!/usr/bin/env python3
"""Phase E Stages 2B & 3B: Sparse L0 Discovery (FastRewireMLP, 2 seeds: s42 & s43).

Implements SPEC.md §4.3:
  - Frozen BF16 Llama-3.1-8B trunk + FP32 rewire_A/B/log_alpha + SDPA + non-reentrant grad-ckpt.
  - 1,024 steps (B_eff=16 = microbatch 4 × grad_accum 4), read_lr=3e-3, mask_lr=0.10, warmup=32.
  - MicrobatchSharedMaskCache (1 uniform noise draw per 4-example microbatch).
  - Freeze at step=960: clears cache & installs deterministic gate BEFORE computing val_ce_before,
    hardens log_alpha (+20 / -20), writes hardening.json, then polishes 961..1024.
  - Pre-specified single-step s42 lambda calibration (band 6 <= nz <= 50, rec >= 0.75; 0.5x/2x once)
    before locking lambda_final for s43. Zero test-1319 peeking.
  - Exports algebraically exact Rank-1 PEFT LoRA (`lora_export/`) for vLLM evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import phase_e_common as pec  # noqa: E402


def run_sparse_l0_loop(
    model,
    *,
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    l0_lambda: float,
    total_steps: int = 1024,
    freeze_after_step: int = 960,
    warmup_steps: int = 32,
    microbatch: int = 4,
    grad_accum: int = 4,
    read_lr: float = 3.0e-3,
    mask_lr: float = 0.10,
    data_seed: int = 42,
    mask_noise_seed: int = 1042,
    pad_token_id: int = pec.LLAMA3_END_OF_TEXT_ID,
    eval_batch_size: int = 8,
    base_val_ce: float | None = None,
    dense_delta_ce: float | None = None,
) -> dict[str, Any]:
    """Core Sparse L0 discovery + freeze + polish loop (CPU-testable on tiny models)."""
    import torch

    device = next(model.parameters()).device
    b_eff = int(microbatch) * int(grad_accum)
    order = pec.build_multi_epoch_order(len(train_items), total_examples_needed=total_steps * b_eff, seed=data_seed)

    read_params: list[Any] = []
    mask_params: list[Any] = []
    for name, p in pec.fast_rewire_trainable_parameters(model):
        if "log_alpha" in name:
            mask_params.append(p)
        else:
            read_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": read_params, "lr": float(read_lr), "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.0},
            {"params": mask_params, "lr": float(mask_lr), "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda step_idx: pec.lr_multiplier(
            min(step_idx + 1, total_steps), warmup=warmup_steps, total=total_steps, min_ratio=0.0
        ),
    )

    cache = pec.MicrobatchSharedMaskCache(seed=mask_noise_seed, device=device)
    pec.set_fast_rewire_gate(model, cache.gate)

    mods = pec.fast_rewire_modules(model)
    step_logs: list[dict[str, Any]] = []
    hardening_info: dict[str, Any] = {}
    frozen = False
    model.train()
    t0 = time.time()

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_slice = order[(step - 1) * b_eff : step * b_eff]
        step_items = [train_items[i] for i in step_slice]
        total_step_tokens = sum(sum(1 for y in it["labels"][1:] if y != -100) for it in step_items)
        if total_step_tokens <= 0:
            raise AssertionError(f"Step {step} has 0 supervised tokens")

        step_nll = 0.0
        for mb_i in range(0, b_eff, microbatch):
            if not frozen:
                cache.clear()
            mb_items = step_items[mb_i : mb_i + microbatch]
            batch = pec.collate_right_padded(mb_items, pad_token_id=pad_token_id, pad_to_multiple_of=8)
            ids = batch["input_ids"].to(device)
            lbl = batch["labels"].to(device)
            mask = batch["attention_mask"].to(device)
            nll_sum, _ = pec.compute_batch_nll_sum(model, ids, lbl, attention_mask=mask)
            (nll_sum / float(total_step_tokens)).backward()
            step_nll += float(nll_sum.item())

        if not frozen and l0_lambda > 0.0:
            exp_act_tensor = sum(pec.hc_expected_active(m.rewire_log_alpha) for m in mods)
            (float(l0_lambda) * exp_act_tensor).backward()
            exp_act_val = float(exp_act_tensor.detach().item())
        else:
            with torch.no_grad():
                exp_act_val = float(sum(pec.hc_expected_active(m.rewire_log_alpha).item() for m in mods))

        # Clip read params only (masks unclipped, matching Phases A-D)
        grad_norm_reads = float(torch.nn.utils.clip_grad_norm_(read_params, max_norm=1.0).item())
        opt.step()
        if step < total_steps:
            sched.step()
        step_ce = step_nll / float(total_step_tokens)

        if step == min(10, total_steps):
            sps10 = (time.time() - t0) / float(step)
            print(f"  [sparse] measured timing (first {step} steps): {sps10:.3f} s/step", flush=True)

        if step % 32 == 0 or step == 1 or step == freeze_after_step or step == total_steps:
            with torch.no_grad():
                all_la = torch.cat([m.rewire_log_alpha.detach().float().cpu() for m in mods])
                nz = int((pec._hc_deterministic_gate(all_la) > 0.0).sum().item())
                med_la = float(all_la.median().item())
            rec = {
                "step": step,
                "train_ce": round(step_ce, 6),
                "nz_det": nz,
                "exp_active": round(exp_act_val, 2),
                "med_log_alpha": round(med_la, 3),
                "grad_norm_reads": round(grad_norm_reads, 4),
                "frozen": bool(frozen),
            }
            step_logs.append(rec)
            print(
                f"  [sparse] step {step:4d}/{total_steps} | nz={nz:6d} exp={exp_act_val:9.1f} "
                f"med_la={med_la:6.2f} ce={step_ce:.4f}",
                flush=True,
            )

        # Freeze at step == freeze_after_step (install deterministic gate BEFORE val_ce_before!)
        if not frozen and step == freeze_after_step:
            cache.clear()
            pec.set_fast_rewire_gate(model, None)
            ev_before = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
            freeze_res = pec.freeze_fast_rewire_masks(model)
            ev_after = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
            drift = float(ev_after["ce"] - ev_before["ce"])
            hardening_info = {
                "freeze_step": int(step),
                "nz_frozen": int(freeze_res["nz_total"]),
                "val_ce_before": round(float(ev_before["ce"]), 6),
                "val_ce_after": round(float(ev_after["ce"]), 6),
                "hardening_drift": round(drift, 6),
                "drift_ok": bool(drift < 0.003),
            }
            print(
                f"  [freeze@step {step}] nz={freeze_res['nz_total']} | "
                f"val_ce {ev_before['ce']:.6f} -> {ev_after['ce']:.6f} (drift={drift:+.6f})",
                flush=True,
            )
            frozen = True
            model.train()

    # Final validation CE with hardened binary masks
    pec.set_fast_rewire_gate(model, None)
    ev_final = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
    val_ce_final = float(ev_final["ce"])
    val_ce_rec = None
    if base_val_ce is not None and dense_delta_ce is not None and dense_delta_ce > 0:
        val_ce_rec = (float(base_val_ce) - val_ce_final) / float(dense_delta_ce)

    wall = time.time() - t0
    survivors = pec.extract_fast_rewire_survivors(model)
    return {
        "l0_lambda": float(l0_lambda),
        "total_steps": int(total_steps),
        "freeze_after_step": int(freeze_after_step),
        "nz_final": len(survivors),
        "val_ce_final": round(val_ce_final, 6),
        "val_ce_recovery": round(val_ce_rec, 6) if val_ce_rec is not None else None,
        "hardening": hardening_info,
        "survivors": survivors,
        "step_logs": step_logs,
        "wall_sec": round(wall, 2),
        "sec_per_step": round(wall / max(total_steps, 1), 4),
    }


def _run_one_seed(
    *,
    model,
    seed: int,
    regime: str,
    l0_lambda: float,
    out_dir: Path,
    mirror_dir: Path | None,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    train_sha: str,
    val_sha: str,
    base_val_ce: float,
    dense_delta_ce: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cfg = {
        "stage": "phase_e_sparse_l0_v1",
        "regime": regime,
        "seed": int(seed),
        "mask_noise_seed": int(1000 + seed),
        "model_id": pec.LLAMA31_8B_REPO,
        "model_rev": pec.LLAMA31_8B_REV,
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "l0_lambda": float(l0_lambda),
        "total_steps": int(args.total_steps),
        "freeze_after_step": int(args.freeze_after_step),
        "warmup_steps": int(args.warmup_steps),
        "microbatch": int(args.microbatch),
        "grad_accum": int(args.grad_accum),
        "read_lr": float(args.read_lr),
        "mask_lr": float(args.mask_lr),
    }
    id_sha = pec.compute_identity_sha256(cfg)
    if pec.restore_from_mirror_if_needed(out_dir, mirror_dir, expected_identity_sha256=id_sha):
        print(f"[SKIP] Sparse {regime} s{seed} already complete (id={id_sha[:12]}...)", flush=True)
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    pec.invalidate_unit_completion(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reset FastRewireMLP state cleanly for this seed
    import torch

    torch.manual_seed(int(seed))
    pec.reset_fast_rewire_reads(model, seed=seed)
    for mod in pec.fast_rewire_modules(model):
        with torch.no_grad():
            mod.rewire_log_alpha.fill_(pec.LOG_ALPHA_INIT)
        mod.rewire_log_alpha.requires_grad_(True)
        mod.rewire_log_alpha.grad = None
        for part in pec.FAST_REWIRE_PARTS:
            b = getattr(mod, f"rewire_B_{part}")
            a = getattr(mod, f"rewire_A_{part}")
            if getattr(b, "_phase_e_hook_handle", None) is not None:
                b._phase_e_hook_handle.remove()
                b._phase_e_hook_handle = None
            b.requires_grad_(True)
            a.requires_grad_(True)

    res = run_sparse_l0_loop(
        model,
        train_items=train_items,
        val_items=val_items,
        l0_lambda=l0_lambda,
        total_steps=args.total_steps,
        freeze_after_step=args.freeze_after_step,
        warmup_steps=args.warmup_steps,
        microbatch=args.microbatch,
        grad_accum=args.grad_accum,
        read_lr=args.read_lr,
        mask_lr=args.mask_lr,
        data_seed=seed,
        mask_noise_seed=1000 + seed,
        eval_batch_size=args.eval_batch_size,
        base_val_ce=base_val_ce,
        dense_delta_ce=dense_delta_ce,
    )

    # Crash-safe save order: weights + LoRA export + logs BEFORE checking hardening assertion
    state_path = pec.save_fast_rewire_state(model, out_dir / "rewire_state.safetensors")
    lora_info = pec.export_rewire_to_peft_lora(model, out_dir / "lora_export", base_model_name=pec.LLAMA31_8B_REPO)
    pdc.write_json_atomic(out_dir / "config.json", cfg)
    pdc.write_json_atomic(out_dir / "survivors.json", res["survivors"])
    pdc.write_json_atomic(out_dir / "hardening.json", res["hardening"])
    pdc.write_jsonl_atomic(out_dir / "steps.jsonl", res["step_logs"])

    summary = {
        "identity_sha256": id_sha,
        "regime": regime,
        "seed": int(seed),
        "env": pdc.runtime_env_info("bf16_trunk_fp32_rewire_sdpa"),
        "l0_lambda": float(l0_lambda),
        "nz_final": int(res["nz_final"]),
        "val_ce_base": round(base_val_ce, 6),
        "delta_ce_dense": round(dense_delta_ce, 6),
        "val_ce_final": res["val_ce_final"],
        "val_ce_recovery": res["val_ce_recovery"],
        "hardening": res["hardening"],
        "rewire_state_sha256": pec.file_sha256(state_path),
        "lora_export_sha256": lora_info["weights_sha256"],
        "wall_sec": res["wall_sec"],
        "sec_per_step": res["sec_per_step"],
    }
    pdc.write_json_atomic(out_dir / "summary.json", summary)

    if not res["hardening"].get("drift_ok", True) and not args.allow_hardening_drift:
        raise AssertionError(f"Hardening drift exceeded 0.003: {res['hardening']}")

    pec.mark_unit_complete(
        out_dir,
        identity_sha256=id_sha,
        payload={
            "nz_final": summary["nz_final"],
            "val_ce_recovery": summary["val_ce_recovery"],
            "lora_export_sha256": summary["lora_export_sha256"],
        },
    )
    if mirror_dir is not None:
        pec.mirror_dir_bytes(out_dir, mirror_dir)
    print(
        f"[DONE sparse:{regime}/s{seed}] λ={l0_lambda:.3e} | nz={summary['nz_final']} | "
        f"val_ce_rec={100.0*(summary['val_ce_recovery'] or 0):.2f}% | wall={summary['wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Stages 2B & 3B: Sparse L0 discovery (s42 & s43)")
    ap.add_argument("--regime", choices=("gold", "k2", "hard_rft"), required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--lambda-override", type=float, default=None)
    ap.add_argument("--no-calibrate-s42", action="store_true")
    ap.add_argument("--total-steps", type=int, default=1024)
    ap.add_argument("--freeze-after-step", type=int, default=960)
    ap.add_argument("--warmup-steps", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--read-lr", type=float, default=3.0e-3)
    ap.add_argument("--mask-lr", type=float, default=0.10)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--allow-hardening-drift", action="store_true")
    ap.add_argument("--override-k2-gate", action="store_true")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    if args.regime in ("k2", "hard_rft"):
        pec.assert_regime_gate_allows_full(args.regime, args.work_root, args.mirror_root, override_gate=args.override_k2_gate)

    regime_dir = args.work_root / args.regime
    mirror_regime = args.mirror_root / args.regime if args.mirror_root else None
    dense_summary_path = regime_dir / f"dense_{args.regime}" / "summary.json"
    if not dense_summary_path.exists():
        raise FileNotFoundError(f"Dense summary required before sparse discovery: {dense_summary_path}")
    dense_summary = json.loads(dense_summary_path.read_text(encoding="utf-8"))
    base_val_ce = float(dense_summary["val_ce_base"])
    dense_delta_ce = float(dense_summary["delta_ce_dense"])
    lam_init = float(args.lambda_override) if args.lambda_override is not None else pec.headroom_scaled_lambda(dense_delta_ce)

    # P1-3 fix: resume from saved lambda_calibration.json if it matches lam_init so relaunch never overwrites calibrated s42!
    cal_path = regime_dir / "lambda_calibration.json"
    mirror_cal_path = (mirror_regime / "lambda_calibration.json") if mirror_regime else None
    if not cal_path.exists() and mirror_cal_path is not None and mirror_cal_path.exists():
        pec.mirror_file_bytes(mirror_cal_path, cal_path)

    cal_record: dict[str, Any] = {"lambda_init": lam_init, "attempts": []}
    lambda_final = lam_init
    already_calibrated = False
    if cal_path.exists() and args.lambda_override is None and not args.no_calibrate_s42:
        saved_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        if (
            isinstance(saved_cal, dict)
            and "lambda_final" in saved_cal
            and abs(float(saved_cal.get("lambda_init", -1.0)) - lam_init) <= 1e-12
        ):
            cal_record = saved_cal
            lambda_final = float(saved_cal["lambda_final"])
            already_calibrated = True
            print(
                f"[resume-cal:{args.regime}] Loaded locked λ_final={lambda_final:.3e} from {cal_path}",
                flush=True,
            )

    train_path = args.data_dir / f"{args.regime}_train.jsonl"
    val_path = args.data_dir / f"{args.regime}_val.jsonl"
    train_items = pdc.load_items_or_sequences(train_path)
    val_items = pdc.load_items_or_sequences(val_path)
    train_sha = pec.file_sha256(train_path)
    val_sha = pec.file_sha256(val_path)

    import torch
    from transformers import AutoModelForCausalLM

    print(f"[sparse:{args.regime}] Loading Llama-3.1-8B BF16 + SDPA (λ_init={lam_init:.3e}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda")
    model.config.use_cache = False
    pec.install_fast_rewire(model, rank=1, seed=42, mask_init=pec.LOG_ALPHA_INIT)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    for idx, seed in enumerate(args.seeds):
        run_dir = regime_dir / f"sparse_{args.regime}_s{seed}"
        m_dir = (mirror_regime / f"sparse_{args.regime}_s{seed}") if mirror_regime else None
        sum_s = _run_one_seed(
            model=model,
            seed=seed,
            regime=args.regime,
            l0_lambda=lambda_final,
            out_dir=run_dir,
            mirror_dir=m_dir,
            train_items=train_items,
            val_items=val_items,
            train_sha=train_sha,
            val_sha=val_sha,
            base_val_ce=base_val_ce,
            dense_delta_ce=dense_delta_ce,
            args=args,
        )
        if idx == 0 and not already_calibrated and not args.no_calibrate_s42 and args.lambda_override is None:
            decision = pec.decide_lambda_calibration(
                lambda_final,
                nz=int(sum_s["nz_final"]),
                val_ce_recovery=float(sum_s["val_ce_recovery"] or 0.0),
            )
            cal_record["attempts"].append({"lambda": lambda_final, "nz": sum_s["nz_final"], "rec": sum_s["val_ce_recovery"], "decision": decision})
            if decision["action"] == "diagnostic_stop":
                cal_record["status"] = "diagnostic_stop"
                pdc.write_json_atomic(cal_path, cal_record)
                if mirror_cal_path:
                    pec.mirror_file_bytes(cal_path, mirror_cal_path)
                raise RuntimeError(f"Sparse {args.regime} s{seed} hit diagnostic_stop: {decision['reason']}")
            if decision["action"] != "accept":
                # Archive first attempt and rerun s42 once with adjusted lambda
                arch_dir = regime_dir / f"sparse_{args.regime}_s{seed}_attempt1"
                pec.mirror_dir_bytes(run_dir, arch_dir)
                if mirror_regime:
                    pec.mirror_dir_bytes(arch_dir, mirror_regime / f"sparse_{args.regime}_s{seed}_attempt1")
                lambda_final = float(decision["next_lambda"])
                print(
                    f"[calibrate:{args.regime}] s{seed} {decision['action']} ({decision['reason']}) -> rerunning at λ={lambda_final:.3e}",
                    flush=True,
                )
                sum_s2 = _run_one_seed(
                    model=model,
                    seed=seed,
                    regime=args.regime,
                    l0_lambda=lambda_final,
                    out_dir=run_dir,
                    mirror_dir=m_dir,
                    train_items=train_items,
                    val_items=val_items,
                    train_sha=train_sha,
                    val_sha=val_sha,
                    base_val_ce=base_val_ce,
                    dense_delta_ce=dense_delta_ce,
                    args=args,
                )
                cal_record["attempts"].append({"lambda": lambda_final, "nz": sum_s2["nz_final"], "rec": sum_s2["val_ce_recovery"], "decision": {"action": "locked_after_recal"}})
            cal_record["lambda_final"] = lambda_final
            pdc.write_json_atomic(cal_path, cal_record)
            if mirror_cal_path:
                pec.mirror_file_bytes(cal_path, mirror_cal_path)

    if args.upload_hf:
        for seed in args.seeds:
            run_dir = regime_dir / f"sparse_{args.regime}_s{seed}"
            pec.upload_folder_to_hf(run_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/sparse_{args.regime}_s{seed}")
        if (regime_dir / "lambda_calibration.json").exists():
            pec.upload_file_to_hf(
                regime_dir / "lambda_calibration.json",
                path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/lambda_calibration.json",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
