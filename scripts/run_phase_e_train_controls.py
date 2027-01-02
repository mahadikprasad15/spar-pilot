#!/usr/bin/env python3
"""Phase E Stages 2C & 3C: Matched Controls (2× Arm B Reset-L0 + 8× Arm C Random LNM).

Implements SPEC.md §4.4:
  - Loads Llama-3.1-8B-Instruct ONCE in BF16 + SDPA, wraps ONCE with FastRewireMLP.
  - Trains 2× Arm B Reset-L0 (s42, s43) + 8× Arm C Random LNM (m0..m7, layer + down_proj norm
    matched within ±10% to s42, excluding s42 ∪ s43).
  - Exact same 1,024-step budget (B_eff=16, read_lr=3e-3, warmup=32, cosine to 0, λ=0, final ckpt),
    zero val473 peeking during training.
  - Timing Gate immediately after Reset-L0 s42 writes timing_projection.json (optional clean stop
    via --max-projected-hours).
  - Exports each control's algebraically exact Rank-1 PEFT LoRA (`lora_export/`) for vLLM eval.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
from pilot_eval import phase_e_common as pec  # noqa: E402


def run_frozen_mask_loop(
    model,
    *,
    active_by_layer: Mapping[int, Sequence[int]],
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]],
    read_seed: int,
    data_seed: int = 42,
    total_steps: int = 1024,
    warmup_steps: int = 32,
    microbatch: int = 4,
    grad_accum: int = 4,
    read_lr: float = 3.0e-3,
    pad_token_id: int = pec.LLAMA3_END_OF_TEXT_ID,
    eval_batch_size: int = 8,
    base_val_ce: float | None = None,
    dense_delta_ce: float | None = None,
) -> dict[str, Any]:
    """Train a fixed binary neuron set from reset (A~N(0,1)/sqrt(d), B=0) with λ=0."""
    import torch

    device = next(model.parameters()).device
    b_eff = int(microbatch) * int(grad_accum)
    order = pec.build_multi_epoch_order(len(train_items), total_examples_needed=total_steps * b_eff, seed=data_seed)

    torch.manual_seed(int(read_seed))
    pec.reset_fast_rewire_reads(model, seed=read_seed)
    pec.set_fast_rewire_frozen_binary_mask(model, active_by_layer)

    read_params = [
        p for name, p in pec.fast_rewire_trainable_parameters(model)
        if "log_alpha" not in name and p.requires_grad
    ]
    if not read_params:
        raise RuntimeError("No active trainable read parameters for frozen mask")

    opt = torch.optim.AdamW(read_params, lr=float(read_lr), betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda step_idx: pec.lr_multiplier(
            min(step_idx + 1, total_steps), warmup=warmup_steps, total=total_steps, min_ratio=0.0
        ),
    )

    model.train()
    t0 = time.time()
    step_logs: list[dict[str, Any]] = []

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_slice = order[(step - 1) * b_eff : step * b_eff]
        step_items = [train_items[i] for i in step_slice]
        total_step_tokens = sum(sum(1 for y in it["labels"][1:] if y != -100) for it in step_items)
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

        grad_norm = float(torch.nn.utils.clip_grad_norm_(read_params, max_norm=1.0).item())
        opt.step()
        if step < total_steps:
            sched.step()

        if step % 128 == 0 or step == 1 or step == total_steps:
            step_logs.append({
                "step": step,
                "train_ce": round(step_nll / float(total_step_tokens), 6),
                "grad_norm": round(grad_norm, 4),
            })

    wall = time.time() - t0
    ev_final = pec.eval_completion_ce(model, val_items, batch_size=eval_batch_size, pad_token_id=pad_token_id)
    val_ce_final = float(ev_final["ce"])
    val_ce_rec = None
    if base_val_ce is not None and dense_delta_ce is not None and dense_delta_ce > 0:
        val_ce_rec = (float(base_val_ce) - val_ce_final) / float(dense_delta_ce)

    return {
        "total_steps": int(total_steps),
        "val_ce_final": round(val_ce_final, 6),
        "val_ce_recovery": round(val_ce_rec, 6) if val_ce_rec is not None else None,
        "wall_sec": round(wall, 2),
        "sec_per_step": round(wall / max(total_steps, 1), 4),
        "step_logs": step_logs,
    }


def _merge_controls_summaries(
    controls_root: Path,
    mirror_controls: Path | None,
    current_summaries: Sequence[Mapping[str, Any]],
    regime: str,
) -> list[dict[str, Any]]:
    """Merge current run summaries with any sealed sibling control units on local or mirror disk.

    Precedence: current run > local ``controls_root`` > ``mirror_controls``.
    Unsealed directories (missing ``complete.json`` or ``summary.json``) are ignored.
    """
    reset_re = re.compile(rf"^{re.escape(regime)}_reset_l0_s(\d+)$")
    lnm_re = re.compile(rf"^{re.escape(regime)}_layer_norm_matched_m(\d+)$")
    by_name: dict[str, dict[str, Any]] = {}

    # Lowest precedence first: mirror, then local, then current run summaries
    for root in (mirror_controls, controls_root):
        if root is None or not root.is_dir():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            if not (reset_re.match(sub.name) or lnm_re.match(sub.name)):
                continue
            if not ((sub / "complete.json").is_file() and (sub / "summary.json").is_file()):
                continue
            try:
                rec = json.loads((sub / "summary.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(rec, dict) and rec.get("name"):
                by_name[str(rec["name"])] = rec

    for rec in current_summaries:
        by_name[str(rec["name"])] = dict(rec)

    def _sort_key(rec: Mapping[str, Any]) -> tuple[int, int, str]:
        name = str(rec.get("name", ""))
        arm = str(rec.get("arm", ""))
        m_r = reset_re.match(name)
        if arm == "arm_b_reset_l0" or m_r:
            return (0, int(m_r.group(1)) if m_r else 10**9, name)
        m_l = lnm_re.match(name)
        if arm == "arm_c_random_lnm" or m_l:
            return (1, int(m_l.group(1)) if m_l else 10**9, name)
        return (2, 0, name)

    return sorted(by_name.values(), key=_sort_key)


def _survivors_to_active_by_layer(survivors: Sequence[Mapping[str, Any]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for s in survivors:
        out.setdefault(int(s["layer"]), []).append(int(s["idx"]))
    return {L: sorted(set(idxs)) for L, idxs in out.items()}


def build_control_run_cfg(
    *,
    regime: str,
    name: str,
    arm: str,
    train_sha: str,
    val_sha: str,
    read_seed: int,
    data_seed: int,
    total_steps: int,
    warmup_steps: int,
    microbatch: int,
    grad_accum: int,
    read_lr: float,
    active_canonical: Mapping[str, list[int]],
) -> dict[str, Any]:
    """Build canonical control run config (preserves historical Gold ``identity_sha256``)."""
    return {
        "stage": "phase_e_control_v1",
        "regime": regime,
        "name": name,
        "arm": arm,
        "model_rev": pec.LLAMA31_8B_REV,
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "read_seed": read_seed,
        "data_seed": data_seed,
        "total_steps": int(total_steps),
        "warmup_steps": int(warmup_steps),
        "microbatch": int(microbatch),
        "grad_accum": int(grad_accum),
        "read_lr": float(read_lr),
        "active_by_layer": dict(active_canonical),
    }


DEFAULT_RANDOM_REF_SEED = 42
DEFAULT_RANDOM_EXCLUDE_SEEDS = (42, 43)


def _compute_extra_seed_overlap(
    active_by_layer: Mapping[int, Sequence[int]],
    survivors_by_seed: Mapping[int, Sequence[Mapping[str, Any]]],
    exclude_seeds: Sequence[int],
) -> dict[str, list[list[int]]]:
    """Report (without mutating) any neurons in a random mask that appear in extra seeds not in ``exclude_seeds``."""
    excl_set = {int(s) for s in exclude_seeds}
    mask_ids = {(int(L), int(idx)) for L, idxs in active_by_layer.items() for idx in idxs}
    overlaps: dict[str, list[list[int]]] = {}
    for s in sorted(survivors_by_seed.keys()):
        if int(s) in excl_set:
            continue
        seed_ids = {(int(item["layer"]), int(item["idx"])) for item in survivors_by_seed[s]}
        hits = sorted(mask_ids & seed_ids)
        if hits:
            overlaps[f"s{int(s)}"] = [[L, idx] for L, idx in hits]
    return overlaps


def prepare_controls_inputs(
    regime: str,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    seeds: Sequence[int],
    *,
    random_ref_seed: int = DEFAULT_RANDOM_REF_SEED,
    random_exclude_seeds: Sequence[int] = DEFAULT_RANDOM_EXCLUDE_SEEDS,
    need_random_arm: bool = True,
) -> dict[str, Any]:
    """Restore missing dense/sparse/data inputs from ``mirror_root`` and load metadata.

    ``exclude_by_layer`` is built ONLY from ``random_exclude_seeds`` (fixed at ``(42, 43)`` by
    default), never from extra Arm B ``seeds`` — so adding Reset-L0 replicates never alters
    sealed Random LNM draws.
    """
    regime_dir = work_root / regime
    mirror_regime = mirror_root / regime if mirror_root else None

    pec.ensure_unit_present_from_mirror(
        regime_dir / f"dense_{regime}",
        (mirror_regime / f"dense_{regime}") if mirror_regime else None,
        required_rel_files=("summary.json",),
    )
    dense_summary_path = regime_dir / f"dense_{regime}" / "summary.json"
    if not dense_summary_path.exists():
        raise FileNotFoundError(f"Missing dense summary for {regime}: {dense_summary_path}")
    dense_summary = json.loads(dense_summary_path.read_text(encoding="utf-8"))

    req_seeds: set[int] = {int(s) for s in seeds}
    excl_seeds_norm = tuple(sorted({int(s) for s in random_exclude_seeds}))
    if need_random_arm:
        req_seeds.add(int(random_ref_seed))
        req_seeds.update(excl_seeds_norm)

    survivors_by_seed: dict[int, list[dict[str, Any]]] = {}
    for s in sorted(req_seeds):
        pec.ensure_unit_present_from_mirror(
            regime_dir / f"sparse_{regime}_s{s}",
            (mirror_regime / f"sparse_{regime}_s{s}") if mirror_regime else None,
            required_rel_files=("survivors.json",),
        )
        sp = regime_dir / f"sparse_{regime}_s{s}" / "survivors.json"
        if not sp.exists():
            raise FileNotFoundError(f"Missing sparse survivors for s{s}: {sp}")
        survivors_by_seed[int(s)] = json.loads(sp.read_text(encoding="utf-8"))

    exclude_by_layer: dict[int, set[int]] = {}
    if need_random_arm:
        for s in excl_seeds_norm:
            for item in survivors_by_seed[s]:
                exclude_by_layer.setdefault(int(item["layer"]), set()).add(int(item["idx"]))

    resolved_data_dir = pec.ensure_regime_data_files_from_mirror(
        regime, data_dir, work_root, mirror_root, splits=("train", "val")
    )
    return {
        "resolved_data_dir": resolved_data_dir,
        "dense_summary": dense_summary,
        "survivors_by_seed": survivors_by_seed,
        "exclude_by_layer": exclude_by_layer,
        "random_ref_seed": int(random_ref_seed),
        "random_exclude_seeds": list(excl_seeds_norm),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Stages 2C & 3C: Reset-L0 (2) + Random LNM (8)")
    ap.add_argument("--regime", choices=pec.PHASE_E_TRAIN_REGIMES, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--random-ref-seed", type=int, default=DEFAULT_RANDOM_REF_SEED)
    ap.add_argument("--random-exclude-seeds", type=int, nargs="+", default=list(DEFAULT_RANDOM_EXCLUDE_SEEDS))
    ap.add_argument("--n-random", type=int, default=8)
    ap.add_argument("--only-arm", choices=("all", "arm_b", "arm_c"), default="all")
    ap.add_argument("--total-steps", type=int, default=1024)
    ap.add_argument("--warmup-steps", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--read-lr", type=float, default=3.0e-3)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--hourly-cost-usd", type=float, default=2.80)
    ap.add_argument("--max-projected-hours", type=float, default=None)
    ap.add_argument("--override-k2-gate", action="store_true")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    if pec.get_regime_spec(args.regime)["gate_file"] is not None:
        pec.assert_regime_gate_allows_full(args.regime, args.work_root, args.mirror_root, override_gate=args.override_k2_gate)

    regime_dir = args.work_root / args.regime
    mirror_regime = args.mirror_root / args.regime if args.mirror_root else None

    need_random_arm = args.only_arm in ("all", "arm_c")
    inputs = prepare_controls_inputs(
        args.regime,
        args.data_dir,
        args.work_root,
        args.mirror_root,
        args.seeds,
        random_ref_seed=args.random_ref_seed,
        random_exclude_seeds=args.random_exclude_seeds,
        need_random_arm=need_random_arm,
    )
    dense_summary = inputs["dense_summary"]
    base_val_ce = float(dense_summary["val_ce_base"])
    dense_delta_ce = float(dense_summary["delta_ce_dense"])
    survivors_by_seed = inputs["survivors_by_seed"]
    exclude_by_layer = inputs["exclude_by_layer"]
    resolved_data_dir = inputs["resolved_data_dir"]

    ref_seed = int(inputs["random_ref_seed"])
    ref_survivors = survivors_by_seed[ref_seed] if need_random_arm else []
    if len(args.seeds) >= 2:
        nz_a, nz_b = len(survivors_by_seed[args.seeds[0]]), len(survivors_by_seed[args.seeds[1]])
        if max(nz_a, nz_b) > 2 * max(min(nz_a, nz_b), 1):
            print(f"[WARN] s{args.seeds[0]} (nz={nz_a}) and s{args.seeds[1]} (nz={nz_b}) differ by >2x", flush=True)

    train_path = resolved_data_dir / f"{args.regime}_train.jsonl"
    val_path = resolved_data_dir / f"{args.regime}_val.jsonl"
    train_items = pdc.load_items_or_sequences(train_path)
    val_items = pdc.load_items_or_sequences(val_path)
    train_sha = pec.file_sha256(train_path)
    val_sha = pec.file_sha256(val_path)

    import torch
    from transformers import AutoModelForCausalLM

    print(f"[controls:{args.regime}] Loading Llama-3.1-8B BF16 + SDPA once ...", flush=True)
    pec.ensure_base_model_present(args.model_dir)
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

    # Compute exact down_proj column norms once for Random LNM sampling
    down_norms_by_layer: dict[int, np.ndarray] = {}
    for mod in pec.fast_rewire_modules(model):
        with torch.no_grad():
            down_norms_by_layer[int(mod.layer)] = (
                mod.down_proj.weight.detach().float().norm(dim=0).cpu().numpy()
            )

    # Build ordered job list: Arm B (2× Reset-L0) then Arm C (8× Random LNM)
    jobs: list[dict[str, Any]] = []
    if args.only_arm in ("all", "arm_b"):
        for s in args.seeds:
            jobs.append({
                "name": f"{args.regime}_reset_l0_s{s}",
                "arm": "arm_b_reset_l0",
                "read_seed": int(s),
                "data_seed": int(s),
                "active_by_layer": _survivors_to_active_by_layer(survivors_by_seed[s]),
                "mask_meta": {"source": f"sparse_{args.regime}_s{s}", "k_total": len(survivors_by_seed[s])},
            })
    if args.only_arm in ("all", "arm_c"):
        for m in range(int(args.n_random)):
            draw_seed = 1500 + 17 * m
            sampled = pdc.sample_random_k_mask(
                ref_survivors,
                down_norms_by_layer,
                exclude_by_layer,
                tier="layer_norm_matched",
                draw_seed=draw_seed,
            )
            extra_ov = _compute_extra_seed_overlap(
                sampled["active_by_layer"], survivors_by_seed, inputs["random_exclude_seeds"]
            )
            sampled["random_ref_seed"] = ref_seed
            sampled["random_exclude_seeds"] = list(inputs["random_exclude_seeds"])
            sampled["overlap_with_extra_seeds"] = extra_ov
            if extra_ov:
                print(
                    f"  [INFO] {args.regime}_layer_norm_matched_m{m} overlaps extra seed winner(s): {extra_ov}",
                    flush=True,
                )
            jobs.append({
                "name": f"{args.regime}_layer_norm_matched_m{m}",
                "arm": "arm_c_random_lnm",
                "read_seed": int(draw_seed),
                "data_seed": int(ref_seed),
                "active_by_layer": sampled["active_by_layer"],
                "mask_meta": sampled,
            })

    controls_root = regime_dir / "controls"
    mirror_controls = (mirror_regime / "controls") if mirror_regime else None
    all_summaries: list[dict[str, Any]] = []
    timing_written = False

    for j_idx, job in enumerate(jobs):
        name = job["name"]
        run_dir = controls_root / name
        m_dir = (mirror_controls / name) if mirror_controls else None

        active_canonical = {str(L): list(v) for L, v in sorted(job["active_by_layer"].items())}
        cfg = build_control_run_cfg(
            regime=args.regime,
            name=name,
            arm=job["arm"],
            train_sha=train_sha,
            val_sha=val_sha,
            read_seed=job["read_seed"],
            data_seed=job["data_seed"],
            total_steps=args.total_steps,
            warmup_steps=args.warmup_steps,
            microbatch=args.microbatch,
            grad_accum=args.grad_accum,
            read_lr=args.read_lr,
            active_canonical=active_canonical,
        )
        id_sha = pec.compute_identity_sha256(cfg)

        if pec.restore_from_mirror_if_needed(run_dir, m_dir, expected_identity_sha256=id_sha):
            s_prev = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            all_summaries.append(s_prev)
            print(
                f"  [SKIP {j_idx+1}/{len(jobs)}] {name} | val_ce_rec={100.0*(s_prev['val_ce_recovery'] or 0):.2f}%",
                flush=True,
            )
            continue

        pec.invalidate_unit_completion(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        res = run_frozen_mask_loop(
            model,
            active_by_layer=job["active_by_layer"],
            train_items=train_items,
            val_items=val_items,
            read_seed=job["read_seed"],
            data_seed=job["data_seed"],
            total_steps=args.total_steps,
            warmup_steps=args.warmup_steps,
            microbatch=args.microbatch,
            grad_accum=args.grad_accum,
            read_lr=args.read_lr,
            eval_batch_size=args.eval_batch_size,
            base_val_ce=base_val_ce,
            dense_delta_ce=dense_delta_ce,
        )

        state_path = pec.save_fast_rewire_state(model, run_dir / "rewire_state.safetensors")
        lora_info = pec.export_rewire_to_peft_lora(model, run_dir / "lora_export", base_model_name=pec.LLAMA31_8B_REPO)
        survivors = pec.extract_fast_rewire_survivors(model)
        pdc.write_json_atomic(run_dir / "config.json", cfg)
        pdc.write_json_atomic(run_dir / "mask_manifest.json", job["mask_meta"])
        pdc.write_json_atomic(run_dir / "survivors.json", survivors)
        pdc.write_jsonl_atomic(run_dir / "steps.jsonl", res["step_logs"])

        summary = {
            "identity_sha256": id_sha,
            "regime": args.regime,
            "name": name,
            "arm": job["arm"],
            "k_total": len(survivors),
            "val_ce_base": round(base_val_ce, 6),
            "delta_ce_dense": round(dense_delta_ce, 6),
            "val_ce_final": res["val_ce_final"],
            "val_ce_recovery": res["val_ce_recovery"],
            "rewire_state_sha256": pec.file_sha256(state_path),
            "lora_export_sha256": lora_info["weights_sha256"],
            "wall_sec": res["wall_sec"],
            "sec_per_step": res["sec_per_step"],
        }
        pdc.write_json_atomic(run_dir / "summary.json", summary)
        pec.mark_unit_complete(
            run_dir,
            identity_sha256=id_sha,
            payload={"val_ce_recovery": summary["val_ce_recovery"], "lora_export_sha256": summary["lora_export_sha256"]},
        )
        all_summaries.append(summary)
        if m_dir is not None:
            pec.mirror_dir_bytes(run_dir, m_dir)

        print(
            f"  [{j_idx+1}/{len(jobs)}] {name:28s} | k={summary['k_total']:3d} | "
            f"CE rec={100.0*(summary['val_ce_recovery'] or 0):6.2f}% | "
            f"{summary['sec_per_step']:.3f} s/step ({summary['wall_sec']:.1f}s)",
            flush=True,
        )

        # Timing Gate right after the very first fresh run
        if not timing_written:
            timing_written = True
            rem_runs = len(jobs) - (j_idx + 1)
            proj_hrs = (summary["wall_sec"] * len(jobs)) / 3600.0
            rem_hrs = (summary["wall_sec"] * rem_runs) / 3600.0
            proj = {
                "measured_on": name,
                "sec_per_step": summary["sec_per_step"],
                "sec_per_run": summary["wall_sec"],
                "total_runs": len(jobs),
                "remaining_runs": rem_runs,
                "projected_total_hours": round(proj_hrs, 3),
                "projected_remaining_hours": round(rem_hrs, 3),
                "est_total_cost_usd": round(proj_hrs * args.hourly_cost_usd, 2),
            }
            pdc.write_json_atomic(controls_root / "timing_projection.json", proj)
            if mirror_controls:
                pec.mirror_file_bytes(controls_root / "timing_projection.json", mirror_controls / "timing_projection.json")
            print(
                f"  [Timing Gate] {summary['sec_per_step']:.3f} s/step -> ~{summary['wall_sec']/60:.1f} min/run | "
                f"{len(jobs)} runs = ~{proj_hrs:.2f} hrs (~${proj['est_total_cost_usd']:.2f} @ ${args.hourly_cost_usd:.2f}/hr)",
                flush=True,
            )
            if args.max_projected_hours is not None and proj_hrs > args.max_projected_hours:
                print(
                    f"[STOP] Projected {proj_hrs:.2f}h > --max-projected-hours {args.max_projected_hours}; stopping cleanly.",
                    flush=True,
                )
                return 0

    # Merge with any sealed sibling control runs (e.g., --only-arm arm_b --seeds 44 45 46 appends
    # to sealed s42/s43 + m0..m7 rather than overwriting controls_summary.json).
    merged_summaries = _merge_controls_summaries(controls_root, mirror_controls, all_summaries, args.regime)

    # Compute Arm B vs Arm C val CE recovery Mann-Whitney summary
    b_recs = [100.0 * s["val_ce_recovery"] for s in merged_summaries if s.get("arm") == "arm_b_reset_l0" and s.get("val_ce_recovery") is not None]
    c_recs = [100.0 * s["val_ce_recovery"] for s in merged_summaries if s.get("arm") == "arm_c_random_lnm" and s.get("val_ce_recovery") is not None]
    stats_block: dict[str, Any] = {"arm_b_ce_rec_pct": b_recs, "arm_c_ce_rec_pct": c_recs}
    if b_recs and c_recs:
        stats_block["arm_b_mean"] = round(float(np.mean(b_recs)), 3)
        stats_block["arm_c_mean"] = round(float(np.mean(c_recs)), 3)
        stats_block["arm_c_std"] = round(float(np.std(c_recs, ddof=1)), 3) if len(c_recs) > 1 else 0.0
        stats_block["gap_pp"] = round(float(np.mean(b_recs) - np.mean(c_recs)), 3)
        stats_block["mwu_one_sided_greater"] = pdc.exact_mann_whitney_u_pvalue(b_recs, c_recs, alternative="greater")
        stats_block["mwu_two_sided"] = pdc.exact_mann_whitney_u_pvalue(b_recs, c_recs, alternative="two-sided")

    controls_summary = {
        "regime": args.regime,
        "n_runs": len(merged_summaries),
        "val_ce_stats": stats_block,
        "runs": merged_summaries,
    }
    pdc.write_json_atomic(controls_root / "controls_summary.json", controls_summary)
    if mirror_controls:
        pec.mirror_file_bytes(controls_root / "controls_summary.json", mirror_controls / "controls_summary.json")
    if args.upload_hf:
        pec.upload_folder_to_hf(controls_root, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/controls")
    print(f"[DONE controls:{args.regime}] val CE stats: {stats_block}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
