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


def _eval_stochastic_ce(
    model,
    val_items: Sequence[dict[str, Any]],
    *,
    batch_size: int = 8,
    pad_token_id: int = pec.LLAMA3_END_OF_TEXT_ID,
    mc_passes: int = 2,
    base_seed: int = 9000,
) -> float:
    """Estimate validation CE under stochastic Hard-Concrete masks matching training microbatches."""
    import torch

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    ces: list[float] = []
    n_passes = max(1, int(mc_passes))
    with torch.inference_mode():
        for p_idx in range(n_passes):
            eval_cache = pec.MicrobatchSharedMaskCache(seed=int(base_seed) + p_idx, device=device)
            pec.set_fast_rewire_gate(model, eval_cache.gate)
            tot_nll = 0.0
            tot_tok = 0
            for start in range(0, len(val_items), max(1, int(batch_size))):
                eval_cache.clear()
                mb = val_items[start : start + max(1, int(batch_size))]
                batch = pec.collate_right_padded(mb, pad_token_id=pad_token_id, pad_to_multiple_of=8)
                ids = batch["input_ids"].to(device)
                lbl = batch["labels"].to(device)
                mask = batch["attention_mask"].to(device)
                nll_sum, n_tok = pec.compute_batch_nll_sum(model, ids, lbl, attention_mask=mask)
                tot_nll += float(nll_sum.item())
                tot_tok += int(n_tok)
            if tot_tok <= 0:
                raise AssertionError("Validation split has 0 supervised tokens")
            ces.append(tot_nll / float(tot_tok))
    if was_training:
        model.train()
    return float(sum(ces) / len(ces))


def _norm_drift_tier(
    norm_drift: float | None,
    *,
    nz_final: int | None = None,
    val_ce_recovery: float | None = None,
    min_recovery: float = 0.50,
) -> str | None:
    """Classify post-freeze health & normalized drift.

    A dead model (``nz_final <= 0``) or an unrecovered model (``val_ce_recovery < min_recovery``)
    is NEVER graded ``excellent`` even when freeze drift is 0.0.
    """
    if nz_final is not None and int(nz_final) <= 0:
        return "collapsed_zero_neurons"
    if val_ce_recovery is not None and float(val_ce_recovery) < float(min_recovery):
        return "poor_recovery"
    if norm_drift is None:
        return None
    ad = float(norm_drift)
    if ad < 0.02:
        return "excellent"
    if ad < 0.05:
        return "acceptable"
    if ad < 0.10:
        return "investigate"
    return "high_background_drift"


def _compute_lr_multiplier_for_step(
    cur_step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    freeze_after_step: int,
    min_lr_ratio: float = 0.0,
    consolidation_lr_ratio: float = 0.0,
) -> float:
    """Cosine LR schedule matching Gold identically during discovery (``cur_step <= freeze_after_step``)
    while optionally holding a consolidation floor ONLY during post-freeze polish (``cur_step > freeze_after_step``).
    """
    base_mult = pec.lr_multiplier(
        min(int(cur_step), int(total_steps)),
        warmup=int(warmup_steps),
        total=int(total_steps),
        min_ratio=float(min_lr_ratio),
    )
    if int(cur_step) > int(freeze_after_step) and float(consolidation_lr_ratio) > 0.0:
        return max(base_mult, float(consolidation_lr_ratio))
    return base_mult


def _check_seed_health(
    summary: dict[str, Any],
    *,
    max_norm_drift: float = 0.10,
    min_recovery: float = 0.50,
) -> tuple[bool, list[str]]:
    """Enforce sparse seed health before accepting a seed or advancing from s42 to s43."""
    reasons: list[str] = []
    nz = int(summary.get("nz_final", 0))
    rec = summary.get("val_ce_recovery")
    h = summary.get("hardening") or {}
    tier = h.get("norm_drift_tier")
    nd_post = h.get("norm_drift_post")
    abs_drift = h.get("hardening_drift")

    if nz <= 0:
        reasons.append("nz_final=0 (collapsed_zero_neurons)")
    if rec is not None and float(rec) < float(min_recovery):
        reasons.append(f"val_ce_recovery={float(rec):.4f}<{min_recovery}")
    if tier in ("collapsed_zero_neurons", "poor_recovery", "high_background_drift"):
        reasons.append(f"norm_drift_tier={tier}")
    if nd_post is not None and float(nd_post) >= float(max_norm_drift):
        reasons.append(f"norm_drift_post={float(nd_post):.4f}>={max_norm_drift}")
    if nd_post is None and abs_drift is not None and float(abs_drift) >= 0.003:
        reasons.append(f"hardening_drift={float(abs_drift):.6f}>=0.003")
    return (len(reasons) == 0), reasons


def _resolve_sparse_run_tag(run_tag: str, target_k: float | None) -> str:
    """Prevent ``--target-k`` reruns from overwriting baseline Hard-Concrete outputs."""
    clean = str(run_tag or "").strip()
    if clean:
        return clean
    if target_k is not None:
        return f"targetk{int(round(float(target_k)))}"
    return ""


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
    min_lr_ratio: float = 0.0,
    consolidation_lr_ratio: float = 0.0,
    target_k: float | None = None,
    dual_lr: float = 1.0e-5,
    mc_eval_passes: int = 2,
    min_health_recovery: float = 0.50,
    max_norm_drift: float = 0.10,
    data_seed: int = 42,
    mask_noise_seed: int = 1042,
    pad_token_id: int = pec.LLAMA3_END_OF_TEXT_ID,
    eval_batch_size: int = 8,
    base_val_ce: float | None = None,
    dense_delta_ce: float | None = None,
) -> dict[str, Any]:
    """Core Sparse L0 discovery + freeze + polish loop (CPU-testable on tiny models)."""
    import math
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
        lr_lambda=lambda step_idx: _compute_lr_multiplier_for_step(
            step_idx + 1,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            freeze_after_step=freeze_after_step,
            min_lr_ratio=float(min_lr_ratio),
            consolidation_lr_ratio=float(consolidation_lr_ratio),
        ),
    )

    cache = pec.MicrobatchSharedMaskCache(seed=mask_noise_seed, device=device)
    pec.set_fast_rewire_gate(model, cache.gate)

    mods = pec.fast_rewire_modules(model)
    total_neurons = float(sum(m.intermediate_size for m in mods))
    current_lambda = float(l0_lambda)
    k_anneal_end = max(int(warmup_steps) + 1, int(0.75 * int(freeze_after_step)))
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

        is_log_step = (step % 32 == 0 or step == 1 or step == freeze_after_step or step == total_steps)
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

        # Snapshot task-only gate gradients before adding L0 term (zero extra backward passes!)
        task_la_grads: list[Any] | None = None
        if is_log_step and not frozen:
            task_la_grads = [
                m.rewire_log_alpha.grad.detach().float().clone()
                if m.rewire_log_alpha.grad is not None
                else torch.zeros_like(m.rewire_log_alpha, dtype=torch.float32)
                for m in mods
            ]

        k_target_step: float | None = None
        if not frozen and (current_lambda > 0.0 or target_k is not None):
            exp_act_tensor = sum(pec.hc_expected_active(m.rewire_log_alpha) for m in mods)
            if current_lambda > 0.0:
                (float(current_lambda) * exp_act_tensor).backward()
            exp_act_val = float(exp_act_tensor.detach().item())
        else:
            with torch.no_grad():
                exp_act_val = float(sum(pec.hc_expected_active(m.rewire_log_alpha).item() for m in mods))

        grad_task_mask_norm = None
        grad_l0_mask_norm = None
        rho_gate_grad = None
        rho_cand = None
        rho_bg = None
        if is_log_step and not frozen and task_la_grads is not None:
            t_sq = 0.0
            l_sq = 0.0
            tc_sq = 0.0
            lc_sq = 0.0
            tb_sq = 0.0
            lb_sq = 0.0
            with torch.no_grad():
                for m, tg in zip(mods, task_la_grads):
                    tot_g = m.rewire_log_alpha.grad.detach().float() if m.rewire_log_alpha.grad is not None else tg
                    lg = tot_g - tg
                    cand = pec._hc_deterministic_gate(m.rewire_log_alpha.detach().float()) > 0.0
                    bg = ~cand
                    t_sq += float((tg * tg).sum().item())
                    l_sq += float((lg * lg).sum().item())
                    if cand.any():
                        tc_sq += float((tg[cand] * tg[cand]).sum().item())
                        lc_sq += float((lg[cand] * lg[cand]).sum().item())
                    if bg.any():
                        tb_sq += float((tg[bg] * tg[bg]).sum().item())
                        lb_sq += float((lg[bg] * lg[bg]).sum().item())
            grad_task_mask_norm = math.sqrt(t_sq)
            grad_l0_mask_norm = math.sqrt(l_sq)
            rho_gate_grad = grad_task_mask_norm / (grad_l0_mask_norm + 1e-12)
            rho_cand = math.sqrt(tc_sq) / (math.sqrt(lc_sq) + 1e-12) if (tc_sq > 0.0 or lc_sq > 0.0) else None
            rho_bg = math.sqrt(tb_sq) / (math.sqrt(lb_sq) + 1e-12) if (tb_sq > 0.0 or lb_sq > 0.0) else None

        # Clip read params only (masks unclipped, matching Phases A-D)
        grad_norm_reads = float(torch.nn.utils.clip_grad_norm_(read_params, max_norm=1.0).item())
        opt.step()

        # Optional Constrained Hard-Concrete dual ascent on lambda_t
        if not frozen and target_k is not None and step >= int(warmup_steps):
            tk = max(1.0, float(target_k))
            if step >= k_anneal_end:
                k_target_step = tk
            else:
                frac = float(step - int(warmup_steps)) / float(max(k_anneal_end - int(warmup_steps), 1))
                k_target_step = math.exp(math.log(max(total_neurons, tk)) * (1.0 - frac) + math.log(tk) * frac)
            violation = (exp_act_val - k_target_step) / max(k_target_step, 1.0)
            current_lambda = max(0.0, min(1.0, current_lambda + float(dual_lr) * violation))

        if step < total_steps:
            sched.step()
        step_ce = step_nll / float(total_step_tokens)

        if step == min(10, total_steps):
            sps10 = (time.time() - t0) / float(step)
            print(f"  [sparse] measured timing (first {step} steps): {sps10:.3f} s/step", flush=True)

        if is_log_step:
            with torch.no_grad():
                la_parts = [m.rewire_log_alpha.detach().float().cpu() for m in mods]
                all_la = torch.cat(la_parts)
                z_all = pec._hc_deterministic_gate(all_la)
                cand_all = z_all > 0.0
                nz = int(cand_all.sum().item())
                med_la = float(all_la.median().item())
                q_vals = torch.quantile(all_la, torch.tensor([0.90, 0.99, 0.999], dtype=torch.float32)).tolist()
                p_act_all = torch.sigmoid(all_la - pec.HC_BETA * math.log(-pec.HC_GAMMA / pec.HC_ZETA))
                bg_exp_active = float(p_act_all[~cand_all].sum().item()) if (~cand_all).any() else 0.0
                surv_per_layer = {}
                for m, lp in zip(mods, la_parts):
                    c_l = int((pec._hc_deterministic_gate(lp) > 0.0).sum().item())
                    if c_l > 0:
                        surv_per_layer[str(m.layer)] = c_l
            rec: dict[str, Any] = {
                "step": step,
                "train_ce": round(step_ce, 6),
                "nz_det": nz,
                "exp_active": round(exp_act_val, 2),
                "background_exp_active": round(bg_exp_active, 2),
                "med_log_alpha": round(med_la, 3),
                "p90_la": round(float(q_vals[0]), 3),
                "p99_la": round(float(q_vals[1]), 3),
                "p999_la": round(float(q_vals[2]), 3),
                "current_lambda": round(float(current_lambda), 9),
                "grad_norm_reads": round(grad_norm_reads, 4),
                "grad_task_mask_norm": round(grad_task_mask_norm, 6) if grad_task_mask_norm is not None else None,
                "grad_l0_mask_norm": round(grad_l0_mask_norm, 6) if grad_l0_mask_norm is not None else None,
                "rho_gate_grad": round(rho_gate_grad, 4) if rho_gate_grad is not None else None,
                "rho_cand": round(rho_cand, 4) if rho_cand is not None else None,
                "rho_bg": round(rho_bg, 4) if rho_bg is not None else None,
                "k_target_step": round(k_target_step, 2) if k_target_step is not None else None,
                "survivors_per_layer": surv_per_layer,
                "frozen": bool(frozen),
            }
            step_logs.append(rec)
            rho_str = f"{rho_gate_grad:.2f}" if rho_gate_grad is not None else "n/a"
            print(
                f"  [sparse] step {step:4d}/{total_steps} | nz={nz:6d} exp={exp_act_val:9.1f} "
                f"bg={bg_exp_active:7.1f} med={med_la:6.2f} lam={current_lambda:.2e} rho={rho_str} ce={step_ce:.4f}",
                flush=True,
            )

        # Freeze at step == freeze_after_step: 4-point trajectory (stoch -> soft -> hard -> consolidated)
        if not frozen and step == freeze_after_step:
            cache.clear()
            val_ce_stoch = _eval_stochastic_ce(
                model,
                val_items,
                batch_size=eval_batch_size,
                pad_token_id=pad_token_id,
                mc_passes=mc_eval_passes,
                base_seed=9000 + int(data_seed),
            )
            pec.set_fast_rewire_gate(model, None)
            ev_before = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
            freeze_res = pec.freeze_fast_rewire_masks(model)
            ev_after = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
            val_ce_soft = float(ev_before["ce"])
            val_ce_hard = float(ev_after["ce"])
            drift = val_ce_hard - val_ce_soft
            norm_drift_raw = (
                float((val_ce_hard - val_ce_stoch) / float(dense_delta_ce))
                if (dense_delta_ce is not None and dense_delta_ce > 0.0)
                else None
            )
            hardening_info = {
                "freeze_step": int(step),
                "nz_frozen": int(freeze_res["nz_total"]),
                "val_ce_stochastic": round(val_ce_stoch, 6),
                "val_ce_soft": round(val_ce_soft, 6),
                "val_ce_hard": round(val_ce_hard, 6),
                "val_ce_before": round(val_ce_soft, 6),
                "val_ce_after": round(val_ce_hard, 6),
                "hardening_drift": round(drift, 6),
                "norm_drift_raw": round(norm_drift_raw, 6) if norm_drift_raw is not None else None,
                "drift_ok": bool(drift < 0.003),
            }
            nd_str = f"{100.0*norm_drift_raw:+.2f}%" if norm_drift_raw is not None else "n/a"
            print(
                f"  [freeze@step {step}] nz={freeze_res['nz_total']} | "
                f"stoch={val_ce_stoch:.6f} -> soft={val_ce_soft:.6f} -> hard={val_ce_hard:.6f} "
                f"(drift={drift:+.6f}, norm_raw={nd_str})",
                flush=True,
            )
            frozen = True
            model.train()

    # Final validation CE with hardened binary masks (point 4: consolidated)
    pec.set_fast_rewire_gate(model, None)
    ev_final = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
    val_ce_final = float(ev_final["ce"])
    val_ce_rec = None
    if base_val_ce is not None and dense_delta_ce is not None and dense_delta_ce > 0:
        val_ce_rec = (float(base_val_ce) - val_ce_final) / float(dense_delta_ce)

    wall = time.time() - t0
    survivors = pec.extract_fast_rewire_survivors(model)
    nz_final = len(survivors)

    if hardening_info:
        hardening_info["val_ce_final_consolidated"] = round(val_ce_final, 6)
        if dense_delta_ce is not None and dense_delta_ce > 0.0:
            norm_drift_post = float((val_ce_final - float(hardening_info["val_ce_stochastic"])) / float(dense_delta_ce))
            hardening_info["norm_drift_post"] = round(norm_drift_post, 6)
            hardening_info["norm_drift_tier"] = _norm_drift_tier(
                norm_drift_post,
                nz_final=nz_final,
                val_ce_recovery=val_ce_rec,
                min_recovery=float(min_health_recovery),
            )
        else:
            hardening_info["norm_drift_post"] = None
            hardening_info["norm_drift_tier"] = _norm_drift_tier(
                None,
                nz_final=nz_final,
                val_ce_recovery=val_ce_rec,
                min_recovery=float(min_health_recovery),
            )
        health_ok, health_failures = _check_seed_health(
            {"nz_final": nz_final, "val_ce_recovery": val_ce_rec, "hardening": hardening_info},
            max_norm_drift=float(max_norm_drift),
            min_recovery=float(min_health_recovery),
        )
        hardening_info["health_ok"] = bool(health_ok)
        hardening_info["health_failures"] = health_failures

    return {
        "l0_lambda": float(l0_lambda),
        "final_lambda": float(current_lambda),
        "total_steps": int(total_steps),
        "freeze_after_step": int(freeze_after_step),
        "nz_final": nz_final,
        "val_ce_final": round(val_ce_final, 6),
        "val_ce_recovery": round(val_ce_rec, 6) if val_ce_rec is not None else None,
        "hardening": hardening_info,
        "survivors": survivors,
        "step_logs": step_logs,
        "wall_sec": round(wall, 2),
        "sec_per_step": round(wall / max(total_steps, 1), 4),
    }


def build_sparse_run_cfg(
    *,
    regime: str,
    seed: int,
    train_sha: str,
    val_sha: str,
    l0_lambda: float,
    total_steps: int,
    freeze_after_step: int,
    warmup_steps: int,
    microbatch: int,
    grad_accum: int,
    read_lr: float,
    mask_lr: float,
    min_lr_ratio: float = 0.0,
    consolidation_lr_ratio: float = 0.0,
    target_k: float | None = None,
    dual_lr: float = 1.0e-5,
    run_tag: str = "",
) -> dict[str, Any]:
    """Build canonical sparse run config (preserves historical Gold ``identity_sha256``)."""
    cfg: dict[str, Any] = {
        "stage": "phase_e_sparse_l0_v1",
        "regime": regime,
        "seed": int(seed),
        "mask_noise_seed": int(1000 + seed),
        "model_id": pec.LLAMA31_8B_REPO,
        "model_rev": pec.LLAMA31_8B_REV,
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "l0_lambda": float(l0_lambda),
        "total_steps": int(total_steps),
        "freeze_after_step": int(freeze_after_step),
        "warmup_steps": int(warmup_steps),
        "microbatch": int(microbatch),
        "grad_accum": int(grad_accum),
        "read_lr": float(read_lr),
        "mask_lr": float(mask_lr),
    }
    if float(min_lr_ratio) != 0.0:
        cfg["min_lr_ratio"] = float(min_lr_ratio)
    if float(consolidation_lr_ratio) != 0.0:
        cfg["consolidation_lr_ratio"] = float(consolidation_lr_ratio)
    if target_k is not None:
        cfg["target_k"] = float(target_k)
        cfg["dual_lr"] = float(dual_lr)
    if run_tag:
        cfg["run_tag"] = str(run_tag)
    return cfg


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
    run_tag: str = "",
    enforce_health: bool = True,
) -> dict[str, Any]:
    cfg = build_sparse_run_cfg(
        regime=regime,
        seed=seed,
        train_sha=train_sha,
        val_sha=val_sha,
        l0_lambda=l0_lambda,
        total_steps=args.total_steps,
        freeze_after_step=args.freeze_after_step,
        warmup_steps=args.warmup_steps,
        microbatch=args.microbatch,
        grad_accum=args.grad_accum,
        read_lr=args.read_lr,
        mask_lr=args.mask_lr,
        min_lr_ratio=args.min_lr_ratio,
        consolidation_lr_ratio=args.consolidation_lr_ratio,
        target_k=args.target_k,
        dual_lr=args.dual_lr,
        run_tag=run_tag,
    )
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
        min_lr_ratio=args.min_lr_ratio,
        consolidation_lr_ratio=args.consolidation_lr_ratio,
        target_k=args.target_k,
        dual_lr=args.dual_lr,
        mc_eval_passes=args.mc_eval_passes,
        min_health_recovery=args.min_health_recovery,
        max_norm_drift=args.max_norm_drift,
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
        "final_lambda": float(res["final_lambda"]),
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
    # Mirror raw evidence BEFORE checking health so any failed seed can still be inspected
    if mirror_dir is not None:
        pec.mirror_dir_bytes(out_dir, mirror_dir)

    health_ok, health_reasons = _check_seed_health(
        summary, max_norm_drift=args.max_norm_drift, min_recovery=args.min_health_recovery
    )
    if enforce_health and not health_ok and not args.allow_hardening_drift:
        raise RuntimeError(
            f"Sparse {regime}/s{seed} failed health gate (complete.json NOT written; "
            f"artifacts saved to {out_dir}): {'; '.join(health_reasons)} | hardening={res['hardening']}"
        )

    if health_ok or args.allow_hardening_drift:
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
        f"val_ce_rec={100.0*(summary['val_ce_recovery'] or 0):.2f}% | "
        f"tier={res['hardening'].get('norm_drift_tier')} | wall={summary['wall_sec']:.1f}s",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Stages 2B & 3B: Sparse L0 discovery (s42 & s43)")
    ap.add_argument("--regime", choices=pec.PHASE_E_TRAIN_REGIMES, required=True)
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
    ap.add_argument("--min-lr-ratio", type=float, default=0.0, help="Global cosine LR floor ratio (default 0.0 to match Gold)")
    ap.add_argument("--consolidation-lr-ratio", type=float, default=0.0, help="Post-freeze-only LR floor ratio (steps > freeze_after_step; discovery matches Gold)")
    ap.add_argument("--target-k", type=float, default=None, help="Enable Constrained Hard-Concrete dual lambda update targeting K expected active neurons")
    ap.add_argument("--dual-lr", type=float, default=1.0e-5, help="Dual ascent step size for --target-k normalized violation")
    ap.add_argument("--run-tag", type=str, default="", help="Optional output suffix (auto-set to targetk<K> when --target-k is used so baseline runs are never overwritten)")
    ap.add_argument("--mc-eval-passes", type=int, default=2, help="Number of MC sampled-mask eval passes for val_ce_stochastic at freeze")
    ap.add_argument("--max-norm-drift", type=float, default=0.10, help="Max allowed post-consolidation normalized freeze drift (fraction of dense_delta_ce)")
    ap.add_argument("--min-health-recovery", type=float, default=0.50, help="Min allowed val CE recovery for a seed to pass the health gate")
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--allow-hardening-drift", action="store_true")
    ap.add_argument("--override-k2-gate", action="store_true")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    if pec.get_regime_spec(args.regime)["gate_file"] is not None:
        pec.assert_regime_gate_allows_full(args.regime, args.work_root, args.mirror_root, override_gate=args.override_k2_gate)

    run_tag = _resolve_sparse_run_tag(args.run_tag, args.target_k)
    dir_prefix = f"sparse_{args.regime}_{run_tag}" if run_tag else f"sparse_{args.regime}"
    cal_fname = f"lambda_calibration_{run_tag}.json" if run_tag else "lambda_calibration.json"

    regime_dir = args.work_root / args.regime
    mirror_regime = args.mirror_root / args.regime if args.mirror_root else None

    # Fix #5: Fresh-pod auto-restore of Dense summary and regime train/val JSONLs from mirror
    pec.ensure_unit_present_from_mirror(
        regime_dir / f"dense_{args.regime}",
        (mirror_regime / f"dense_{args.regime}") if mirror_regime else None,
        required_rel_files=("summary.json",),
    )
    dense_summary_path = regime_dir / f"dense_{args.regime}" / "summary.json"
    if not dense_summary_path.exists():
        raise FileNotFoundError(f"Dense summary required before sparse discovery: {dense_summary_path}")
    dense_summary = json.loads(dense_summary_path.read_text(encoding="utf-8"))
    base_val_ce = float(dense_summary["val_ce_base"])
    dense_delta_ce = float(dense_summary["delta_ce_dense"])
    lam_init = float(args.lambda_override) if args.lambda_override is not None else pec.headroom_scaled_lambda(dense_delta_ce)

    # P1-3 fix: resume from saved lambda_calibration.json if it matches lam_init so relaunch never overwrites calibrated s42!
    cal_path = regime_dir / cal_fname
    mirror_cal_path = (mirror_regime / cal_fname) if mirror_regime else None
    if not cal_path.exists() and mirror_cal_path is not None and mirror_cal_path.exists():
        pec.mirror_file_bytes(mirror_cal_path, cal_path)

    cal_record: dict[str, Any] = {"lambda_init": lam_init, "run_tag": run_tag, "attempts": []}
    lambda_final = lam_init
    already_calibrated = False
    if cal_path.exists() and args.lambda_override is None and not args.no_calibrate_s42:
        saved_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        if (
            isinstance(saved_cal, dict)
            and "lambda_final" in saved_cal
            and saved_cal.get("status") not in ("diagnostic_stop", "failed_after_recal", "high_background_drift_stop")
            and abs(float(saved_cal.get("lambda_init", -1.0)) - lam_init) <= 1e-12
        ):
            cal_record = saved_cal
            lambda_final = float(saved_cal["lambda_final"])
            already_calibrated = True
            print(
                f"[resume-cal:{args.regime}] Loaded locked λ_final={lambda_final:.3e} from {cal_path}",
                flush=True,
            )

    resolved_data_dir = pec.ensure_regime_data_files_from_mirror(
        args.regime, args.data_dir, args.work_root, args.mirror_root, splits=("train", "val")
    )

    train_path = resolved_data_dir / f"{args.regime}_train.jsonl"
    val_path = resolved_data_dir / f"{args.regime}_val.jsonl"
    train_items = pdc.load_items_or_sequences(train_path)
    val_items = pdc.load_items_or_sequences(val_path)
    train_sha = pec.file_sha256(train_path)
    val_sha = pec.file_sha256(val_path)

    import torch
    from transformers import AutoModelForCausalLM

    print(f"[sparse:{args.regime}] Loading Llama-3.1-8B BF16 + SDPA (λ_init={lam_init:.3e}, tag={run_tag or 'default'}) ...", flush=True)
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
        run_dir = regime_dir / f"{dir_prefix}_s{seed}"
        m_dir = (mirror_regime / f"{dir_prefix}_s{seed}") if mirror_regime else None
        can_calibrate = (
            idx == 0
            and not already_calibrated
            and not args.no_calibrate_s42
            and args.lambda_override is None
            and args.target_k is None
        )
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
            run_tag=run_tag,
            enforce_health=(not can_calibrate),
        )
        if can_calibrate:
            h1 = sum_s.get("hardening") or {}
            # High background drift cannot be fixed by halving lambda (Adam cancels lambda on background) -> stop immediately
            if h1.get("norm_drift_tier") == "high_background_drift" and not args.allow_hardening_drift:
                cal_record["attempts"].append({"lambda": lambda_final, "nz": sum_s["nz_final"], "rec": sum_s["val_ce_recovery"], "tier": h1.get("norm_drift_tier")})
                cal_record["status"] = "high_background_drift_stop"
                pdc.write_json_atomic(cal_path, cal_record)
                if mirror_cal_path:
                    pec.mirror_file_bytes(cal_path, mirror_cal_path)
                raise RuntimeError(
                    f"Sparse {args.regime} s{seed} hit high_background_drift (norm_drift_post={h1.get('norm_drift_post')}); "
                    "stopping before s43 (inspect or rerun with --target-k / higher mask_lr)."
                )
            decision = pec.decide_lambda_calibration(
                lambda_final,
                nz=int(sum_s["nz_final"]),
                val_ce_recovery=float(sum_s["val_ce_recovery"] or 0.0),
            )
            cal_record["attempts"].append({"lambda": lambda_final, "nz": sum_s["nz_final"], "rec": sum_s["val_ce_recovery"], "tier": h1.get("norm_drift_tier"), "decision": decision})
            if decision["action"] == "diagnostic_stop":
                cal_record["status"] = "diagnostic_stop"
                pdc.write_json_atomic(cal_path, cal_record)
                if mirror_cal_path:
                    pec.mirror_file_bytes(cal_path, mirror_cal_path)
                raise RuntimeError(f"Sparse {args.regime} s{seed} hit diagnostic_stop: {decision['reason']}")
            if decision["action"] != "accept":
                # Archive first attempt and rerun s42 once with adjusted lambda
                arch_dir = regime_dir / f"{dir_prefix}_s{seed}_attempt1"
                pec.mirror_dir_bytes(run_dir, arch_dir)
                if mirror_regime:
                    pec.mirror_dir_bytes(arch_dir, mirror_regime / f"{dir_prefix}_s{seed}_attempt1")
                lambda_final = float(decision["next_lambda"])
                print(
                    f"[calibrate:{args.regime}] s{seed} {decision['action']} ({decision['reason']}) -> rerunning at λ={lambda_final:.3e}",
                    flush=True,
                )
                try:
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
                        run_tag=run_tag,
                        enforce_health=True,
                    )
                except RuntimeError as exc:
                    cal_record["attempts"].append({"lambda": lambda_final, "status": "failed_health_gate", "error": str(exc)})
                    cal_record["status"] = "failed_after_recal"
                    pdc.write_json_atomic(cal_path, cal_record)
                    if mirror_cal_path:
                        pec.mirror_file_bytes(cal_path, mirror_cal_path)
                    raise
                cal_record["attempts"].append({"lambda": lambda_final, "nz": sum_s2["nz_final"], "rec": sum_s2["val_ce_recovery"], "tier": (sum_s2.get("hardening") or {}).get("norm_drift_tier"), "decision": {"action": "locked_after_recal"}})
            else:
                # Accepted on first attempt: still enforce health gate before locking lambda_final
                ok1, reasons1 = _check_seed_health(sum_s, max_norm_drift=args.max_norm_drift, min_recovery=args.min_health_recovery)
                if not ok1 and not args.allow_hardening_drift:
                    cal_record["status"] = "failed_health_gate"
                    pdc.write_json_atomic(cal_path, cal_record)
                    if mirror_cal_path:
                        pec.mirror_file_bytes(cal_path, mirror_cal_path)
                    raise RuntimeError(f"Sparse {args.regime} s{seed} failed health gate: {'; '.join(reasons1)}")
            cal_record["status"] = "locked"
            cal_record["lambda_final"] = lambda_final
            pdc.write_json_atomic(cal_path, cal_record)
            if mirror_cal_path:
                pec.mirror_file_bytes(cal_path, mirror_cal_path)

    if args.upload_hf:
        for seed in args.seeds:
            run_dir = regime_dir / f"{dir_prefix}_s{seed}"
            pec.upload_folder_to_hf(run_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/{dir_prefix}_s{seed}")
        if (regime_dir / cal_fname).exists():
            pec.upload_file_to_hf(
                regime_dir / cal_fname,
                path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/{cal_fname}",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
