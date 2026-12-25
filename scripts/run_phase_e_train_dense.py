#!/usr/bin/env python3
"""Phase E Stages 2A & 3A: Dense Rank-1 LoRA SFT (Gold or Sampling-SFT k=2).

Trains a Rank-1 PEFT LoRA across all 7 linear projections (q/k/v/o/gate/up/down, r=1, alpha=1)
on frozen BF16 Llama-3.1-8B-Instruct with FP32 LoRA master weights, SDPA, and non-reentrant
gradient checkpointing for 2 full epochs (B_eff=16 = microbatch 4 × grad_accum 4).

Computes Base val CE BEFORE wrapping with PEFT (avoiding PEFT disable_adapter() grad-flag bugs),
logs val CE every 0.5 epochs, exports the final 2-epoch adapter + recommended headroom-scaled lambda,
and mirrors artifacts safely via shutil.copyfile.
"""
from __future__ import annotations

import argparse
import json
import math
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

DENSE_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def run_dense_training_loop(
    model,
    *,
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    epochs: float,
    microbatch: int,
    grad_accum: int,
    lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
    seed: int,
    pad_token_id: int,
    eval_batch_size: int = 8,
    base_val_ce: float | None = None,
) -> dict[str, Any]:
    """Core dense training loop (callable directly on tiny CPU models in unit tests)."""
    import torch

    device = next(model.parameters()).device
    b_eff = int(microbatch) * int(grad_accum)
    total_examples = int(math.floor(len(train_items) * float(epochs)))
    total_steps = max(1, total_examples // b_eff)
    order = pec.build_multi_epoch_order(len(train_items), total_examples_needed=total_steps * b_eff, seed=seed)

    # Ensure all trainable parameters stay strictly FP32
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found on dense model")
    for p in trainable_params:
        if p.dtype != torch.float32:
            p.data = p.data.float()

    opt = torch.optim.AdamW(trainable_params, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda step_idx: pec.lr_multiplier(
            min(step_idx + 1, total_steps), warmup=warmup_steps, total=total_steps, min_ratio=min_lr_ratio
        ),
    )

    # Eval points at 0.5, 1.0, 1.5, 2.0 epochs (plus final step)
    steps_per_half_epoch = max(1, round((len(train_items) * 0.5) / b_eff))
    eval_steps = set(range(steps_per_half_epoch, total_steps + 1, steps_per_half_epoch))
    eval_steps.add(total_steps)

    val_curve: list[dict[str, Any]] = []
    if base_val_ce is not None:
        val_curve.append({"step": 0, "epoch": 0.0, "val_ce": round(float(base_val_ce), 6)})

    step_logs: list[dict[str, Any]] = []
    model.train()
    t0 = time.time()
    t_first10_end = None

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_slice = order[(step - 1) * b_eff : step * b_eff]
        step_items = [train_items[i] for i in step_slice]
        total_step_tokens = sum(sum(1 for y in it["labels"][1:] if y != -100) for it in step_items)
        if total_step_tokens <= 0:
            raise AssertionError(f"Step {step} has 0 supervised tokens")

        step_nll = 0.0
        for mb_i in range(0, b_eff, microbatch):
            mb_items = step_items[mb_i : mb_i + microbatch]
            batch = pec.collate_right_padded(mb_items, pad_token_id=pad_token_id, pad_to_multiple_of=8)
            ids = batch["input_ids"].to(device)
            lbl = batch["labels"].to(device)
            mask = batch["attention_mask"].to(device)
            nll_sum, _ = pec.compute_batch_nll_sum(model, ids, lbl, attention_mask=mask)
            (nll_sum / float(total_step_tokens)).backward()
            step_nll += float(nll_sum.item())

        cur_lr = float(opt.param_groups[0]["lr"])
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        opt.step()
        if step < total_steps:
            sched.step()
        step_ce = step_nll / float(total_step_tokens)
        epoch_pos = (step * b_eff) / float(len(train_items))

        if step == min(10, total_steps):
            t_first10_end = time.time()
            sps = (t_first10_end - t0) / float(step)
            print(f"  [dense] measured timing (first {step} steps): {sps:.3f} s/step", flush=True)

        rec: dict[str, Any] = {
            "step": step,
            "epoch": round(epoch_pos, 4),
            "train_ce": round(step_ce, 6),
            "lr": cur_lr,
            "grad_norm": round(grad_norm, 4),
            "tokens": int(total_step_tokens),
        }
        if step in eval_steps:
            ev = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
            rec["val_ce"] = round(float(ev["ce"]), 6)
            val_curve.append({"step": step, "epoch": round(epoch_pos, 4), "val_ce": round(float(ev["ce"]), 6)})
            print(
                f"  [dense] step {step:4d}/{total_steps} (ep {epoch_pos:.2f}) | "
                f"train_ce={step_ce:.4f} | val_ce={ev['ce']:.6f} | lr={cur_lr:.2e}",
                flush=True,
            )
        elif step % 50 == 0 or step == 1:
            print(
                f"  [dense] step {step:4d}/{total_steps} (ep {epoch_pos:.2f}) | "
                f"train_ce={step_ce:.4f} | grad_norm={grad_norm:.3f} | lr={cur_lr:.2e}",
                flush=True,
            )
        step_logs.append(rec)

    wall = time.time() - t0
    final_val_ce = float(val_curve[-1]["val_ce"])
    return {
        "total_steps": int(total_steps),
        "b_eff": int(b_eff),
        "wall_sec": round(wall, 2),
        "sec_per_step": round(wall / max(total_steps, 1), 4),
        "val_ce_final": round(final_val_ce, 6),
        "val_curve": val_curve,
        "step_logs": step_logs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Stages 2A & 3A: Dense Rank-1 LoRA training")
    ap.add_argument("--regime", choices=pec.PHASE_E_TRAIN_REGIMES, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--mirror-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or Path(f"/root/phase-e-work/{args.regime}/dense_{args.regime}")
    mirror_dir = args.mirror_dir or Path(f"/workspace/neuron-audit/c-attribution/phase-e/{args.regime}/dense_{args.regime}")

    resolved_data_dir = pec.resolve_regime_data_dir(args.regime, args.data_dir, out_dir.parent.parent)
    train_path = resolved_data_dir / f"{args.regime}_train.jsonl"
    val_path = resolved_data_dir / f"{args.regime}_val.jsonl"
    train_items = pdc.load_items_or_sequences(train_path)
    val_items = pdc.load_items_or_sequences(val_path)

    cfg = {
        "stage": "phase_e_dense_lora_v1",
        "regime": args.regime,
        "model_id": pec.LLAMA31_8B_REPO,
        "model_rev": pec.LLAMA31_8B_REV,
        "train_sha256": pec.file_sha256(train_path),
        "val_sha256": pec.file_sha256(val_path),
        "n_train": len(train_items),
        "n_val": len(val_items),
        "epochs": float(args.epochs),
        "microbatch": int(args.microbatch),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "min_lr_ratio": float(args.min_lr_ratio),
        "warmup_steps": int(args.warmup_steps),
        "rank": int(args.rank),
        "lora_alpha": int(args.rank),
        "target_modules": list(DENSE_TARGET_MODULES),
        "seed": int(args.seed),
        "dtype_trunk": "bfloat16",
        "dtype_lora": "float32",
        "attn_implementation": "sdpa",
    }
    id_sha = pec.compute_identity_sha256(cfg)
    if pec.restore_from_mirror_if_needed(out_dir, mirror_dir, expected_identity_sha256=id_sha):
        print(f"[SKIP] Dense {args.regime} already complete (id={id_sha[:12]}...)", flush=True)
        if args.upload_hf:
            pec.upload_folder_to_hf(out_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/dense_{args.regime}")
        return 0

    pec.invalidate_unit_completion(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(int(args.seed))
    print(f"[dense:{args.regime}] Loading Llama-3.1-8B BF16 + SDPA ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda")
    model.config.use_cache = False

    # Measure Base val CE BEFORE wrapping with PEFT (avoids disable_adapter() requires_grad pitfall)
    base_ev = pec.eval_completion_ce(model, val_items, batch_size=args.eval_batch_size)
    base_val_ce = float(base_ev["ce"])
    print(f"[dense:{args.regime}] Base val CE = {base_val_ce:.6f} ({base_ev['total_tokens']} tok)", flush=True)

    lora_cfg = LoraConfig(
        r=int(args.rank),
        lora_alpha=int(args.rank),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(DENSE_TARGET_MODULES),
    )
    model = get_peft_model(model, lora_cfg)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    res = run_dense_training_loop(
        model,
        train_items=train_items,
        val_items=val_items,
        epochs=args.epochs,
        microbatch=args.microbatch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        pad_token_id=pec.LLAMA3_END_OF_TEXT_ID,
        eval_batch_size=args.eval_batch_size,
        base_val_ce=base_val_ce,
    )

    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir), safe_serialization=True)

    delta_ce = base_val_ce - float(res["val_ce_final"])
    rec_lambda = pec.headroom_scaled_lambda(delta_ce) if delta_ce > 0 else None
    summary = {
        "identity_sha256": id_sha,
        "regime": args.regime,
        "env": pdc.runtime_env_info("bf16_trunk_fp32_lora_sdpa"),
        "val_ce_base": round(base_val_ce, 6),
        "val_ce_dense": round(float(res["val_ce_final"]), 6),
        "delta_ce_dense": round(delta_ce, 6),
        "recommended_lambda_init": round(rec_lambda, 8) if rec_lambda is not None else None,
        "adapter_sha256": pec.dir_safetensors_sha256(adapter_dir),
        "total_steps": res["total_steps"],
        "wall_sec": res["wall_sec"],
        "sec_per_step": res["sec_per_step"],
        "val_curve": res["val_curve"],
    }
    pdc.write_json_atomic(out_dir / "config.json", cfg)
    pdc.write_jsonl_atomic(out_dir / "steps.jsonl", res["step_logs"])
    pdc.write_json_atomic(out_dir / "val_ce_curve.json", res["val_curve"])
    pdc.write_json_atomic(out_dir / "summary.json", summary)
    pec.mark_unit_complete(
        out_dir,
        identity_sha256=id_sha,
        payload={
            "delta_ce_dense": summary["delta_ce_dense"],
            "recommended_lambda_init": summary["recommended_lambda_init"],
            "adapter_sha256": summary["adapter_sha256"],
        },
    )
    print(
        f"[DONE dense:{args.regime}] base={base_val_ce:.6f} -> dense={res['val_ce_final']:.6f} "
        f"| ΔCE={delta_ce:.6f} | λ_init={rec_lambda:.3e} | wall={res['wall_sec']:.1f}s",
        flush=True,
    )

    if mirror_dir:
        pec.mirror_dir_bytes(out_dir, mirror_dir)
        print(f"[mirror] -> {mirror_dir}", flush=True)
    if args.upload_hf:
        pec.upload_folder_to_hf(out_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/dense_{args.regime}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
