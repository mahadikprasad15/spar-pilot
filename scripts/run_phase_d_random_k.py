"""Phase D Stage 3: Three-Arm Random-K & Reset-L0 Controls (Option 1B + Option 2A).

Separates neuron identity from both numerical precision and joint-discovery optimization
history, with ZERO ``val128`` selection peeking and full parity with sealed Phases A-C:

  - Arm A (Historical Reference): Sealed strict-FP32 joint-discovery L0 runs (``L0_REF_RECOVERY``).
  - Arm B (``Reset-L0``, both seeds s42 & s43): Exact discovered survivor IDs reset
    (``A ~ N(0,1)/sqrt(d)``, ``B = 0``, fresh AdamW) and retrained from scratch in
    FP32+TF32 for 16 epochs (1,024 steps, fixed ``read_lr = 3e-3``, final checkpoint,
    exact ``sp.full_order`` multi-epoch batch ordering).
    A vs B measures the joint-discovery trajectory effect (+ TF32 drift);
    B vs C isolates pure neuron identity under matched precision, recipe, and history.
  - Arm C Primary (``Random-K``): ``M=5`` ``layer_matched`` + ``M=8`` ``layer_norm_matched``
    (±10% ``down_proj`` norm, excluding union of both L0 seeds' survivor IDs) for Gold
    (K=12) and Self-Distilled k=2 (K=19), trained with the exact same fixed ``read_lr = 3e-3`` /
    16-epoch / ``sp.full_order`` / final-checkpoint recipe. Every draw logs raw + R-Lens
    principal-angle spectrum & subspace projection to both L0 seeds.
  - Arm C Secondary (Option 2A LR sensitivity): Deterministically carves an internal
    ``448 train / 64 dev`` split from ``train-512`` (never touches ``val128``), sweeps
    ``read_lr in {1e-3, 3e-3, 1e-2}`` across 3 predetermined ``layer_norm_matched`` draws,
    picks the LR minimizing mean ``dev-64`` CE, and (if != 3e-3) precommits to retraining
    ``M=5`` ``layer_norm_matched`` draws on all 512 train items at ``dev_best_lr`` (final ckpt).
  - Optional GRPO (``--include-grpo``): REQUIRES a separate out-of-sample
    ``--grpo-train-stream`` (the 512-question ``PC-D1`` pool ``distill-r2`` trained on),
    verifies zero ID overlap with ``val128`` stream, saves weights + ``complete.json`` per draw,
    and reports descriptive-only out-of-sample KL recovery (1 seed requires M >= 20 for p < 0.05).

Staged execution & timing gate:
  Use ``--stages arm_b`` first to measure true A100 ``sec_per_step`` and write
  ``timing_projection.json`` before running ``--stages primary`` and ``--stages lr_probe``
  (default runs all three: ``--stages arm_b,primary,lr_probe``).

Usage on A100 Pod:
  python scripts/run_phase_d_random_k.py \\
    --model-dir /workspace/neuron-audit/inputs/models/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \\
    --artifacts-root /workspace/neuron-audit/c-attribution \\
    --out-dir /workspace/neuron-audit/c-attribution/phase-d/stage3_random_k \\
    --regimes gold,k2 --m-layer 5 --m-norm 8
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import hard_concrete as hc  # noqa: E402
from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import rewire_module as rm  # noqa: E402
from pilot_eval import sparse_rewiring_k2_plan as sp_k2  # noqa: E402
from pilot_eval import sparse_rewiring_plan as sp  # noqa: E402
from scripts import run_phase_b_causal_suite as pb  # noqa: E402
from scripts import run_phase_d_ce_decomp as s1  # noqa: E402
from scripts import run_phase_d_clean_gold as s2  # noqa: E402

# Sealed Arm A (Historical joint-discovery strict-FP32 L0) recovery percentages
L0_REF_RECOVERY: dict[str, list[float]] = {
    "gold": [93.5, 95.7],  # Gold R1 s42 (11n), s43 (12n)
    "k2": [91.9, 91.7],    # k=2 R1 s42 (19n), s43 (20n)
    "grpo": [52.6],        # distill-r2 (4n)
}
PRIMARY_READ_LR: float = 3.0e-3
LR_SWEEP_CANDIDATES: tuple[float, ...] = (1.0e-3, 3.0e-3, 1.0e-2)

DEFAULT_STAGE3_PATHS: dict[str, Any] = {
    "train_gold_items": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production/c-attribution/sparse-rewiring/inputs/training.items.json",
    "train_k2_items": "/workspace/neuron-audit/c-attribution/sparse-rewiring-k2/stage1/train-k2-targets.json",
    "cohort150_items": "/workspace/neuron-audit/c-attribution/sparse-rewiring-production/c-attribution/sparse-rewiring/inputs/evaluation.items.json",
}


def _load_items(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)
        items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected non-empty list")
    out = []
    for it in items:
        rec = dict(it)
        rec["input_ids"] = [int(x) for x in rec["input_ids"]]
        rec["labels"] = [int(x) for x in rec["labels"]]
        out.append(rec)
    return out


def _build_regime_step_batches(
    train_items: Sequence[Mapping[str, Any]],
    order_json: str | None,
    *,
    epochs: int,
    base_seed: int = 42,
) -> tuple[list[list[int]], str]:
    """Build exact multi-epoch step batches matching sealed Phases A-C:
    - If ``len(train_items) % 8 == 0`` (e.g., Gold 512 or opt_train 448): uses ``sp.full_order``.
    - If ``len(train_items) % 8 != 0`` (e.g., Sampling k=2 477 covered items): uses sealed
      ``sp_k2.full_order_k2`` with Gold's 512-slot ``order.json`` (64 steps/epoch: 29x8 + 35x7)
      or ``sp_k2.partition_epoch_batches`` when no ``order.json`` is supplied.
    """
    n = len(train_items)
    if n % 8 == 0:
        steps_per_epoch = n // 8
        total_steps = epochs * steps_per_epoch
        ep1_ids, src = s2._load_epoch1_order(train_items, order_json, base_seed=base_seed)
        return s2._build_step_batches(train_items, ep1_ids, steps=total_steps, examples_per_step=8, base_seed=base_seed), src

    covered_ids = [str(it["id"]) for it in train_items]
    id_to_idx = {tid: i for i, tid in enumerate(covered_ids)}
    steps_per_epoch = 64 if n >= 440 else max(round(n / 8), 1)
    total_steps = epochs * steps_per_epoch

    if order_json is not None:
        p = Path(order_json)
        if not p.is_file():
            raise FileNotFoundError(f"order_json not found: {order_json}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        seq = raw.get("batches") or raw.get("order") or raw.get("steps") or [] if isinstance(raw, dict) else raw
        gold_ids = [str(x) for b in seq for x in b] if (seq and isinstance(seq[0], list)) else [str(x) for x in seq]
        if len(gold_ids) == steps_per_epoch * 8 and set(covered_ids).issubset(set(gold_ids)):
            id_batches = sp_k2.full_order_k2(
                covered_ids, gold_ids, steps=total_steps, steps_per_epoch=steps_per_epoch,
                nominal_batch_size=8, base_seed=base_seed,
            )
            return [[id_to_idx[tid] for tid in b] for b in id_batches], f"full_order_k2:{order_json}"

    id_batches: list[list[str]] = []
    for epoch in range(1, epochs + 1):
        shuffled = list(covered_ids)
        random.Random(base_seed + epoch - 1).shuffle(shuffled)
        id_batches.extend(sp_k2.partition_epoch_batches(shuffled, steps_per_epoch))
    return [[id_to_idx[tid] for tid in b] for b in id_batches[:total_steps]], f"partition_k2_seed{base_seed}"


def _extract_survivors_from_ckpt(ckpt_dir: str | Path, down_norms: Mapping[int, np.ndarray]) -> list[dict[str, Any]]:
    p = Path(ckpt_dir)
    st_file = p / "rewire_state.safetensors" if p.is_dir() else p
    sd = load_file(str(st_file))
    survivors: list[dict[str, Any]] = []
    for k, v in sorted(sd.items()):
        if not k.endswith("rewire_log_alpha"):
            continue
        parts = k.split(".")
        L = int(next(parts[i + 1] for i, tok in enumerate(parts) if tok == "layers"))
        la = v.float().cpu()
        z_det = hc.deterministic_gate(la)
        act = torch.nonzero(z_det > 0.0, as_tuple=False).flatten().tolist()
        for j in act:
            survivors.append({
                "layer": L,
                "idx": int(j),
                "label": f"L{L} #{j}",
                "v_norm": float(down_norms[L][int(j)]),
            })
    return survivors


def _active_by_layer_from_survivors(survivors: Sequence[Mapping[str, Any]]) -> dict[int, list[int]]:
    active: dict[int, list[int]] = {}
    for s in survivors:
        active.setdefault(int(s["layer"]), []).append(int(s["idx"]))
    return {L: sorted(set(v)) for L, v in active.items()}


def _survivors_from_active_map(active_by_layer: Mapping[int, Sequence[int]]) -> list[dict[str, Any]]:
    return [
        {"layer": int(L), "idx": int(j), "label": f"L{L} #{j}"}
        for L in sorted(active_by_layer.keys())
        for j in active_by_layer[L]
    ]


@torch.no_grad()
def _eval_ce_strict_fp32(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[float, int]:
    """Compute exact strict-FP32 CE (backbone remains FP32 throughout)."""
    pdc.set_strict_fp32()
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for it in items:
        inp = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
        labels = it["labels"]
        sup_pos = [i for i, v in enumerate(labels) if v != -100 and i >= 1]
        logits = model(input_ids=inp, use_cache=False).logits[0].float()
        pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
        tgt = torch.tensor([labels[i] for i in sup_pos], dtype=torch.long, device=device)
        total_nll += float(F.cross_entropy(logits.index_select(0, pred_pos), tgt, reduction="sum").item())
        total_tok += len(sup_pos)
    return total_nll / max(total_tok, 1), total_tok


def _snapshot_reads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if "rewire_" in k}


def _restore_reads(model: torch.nn.Module, snap: Mapping[str, torch.Tensor], device: torch.device) -> None:
    cur = {k: v for k, v in model.named_parameters() if "rewire_" in k}
    with torch.no_grad():
        for k, t in snap.items():
            if k in cur:
                cur[k].copy_(t.to(device=device, dtype=cur[k].dtype))


def _schedule_mult(step: int, *, warmup_steps: int, total_steps: int) -> float:
    if total_steps > warmup_steps:
        return float(sp.lr_multiplier(step, warmup=warmup_steps, total=total_steps))
    if total_steps <= 1:
        return 1.0
    return 0.5 * (1.0 + math.cos(math.pi * (step - 1) / (total_steps - 1)))


def _train_frozen_mask_sft(
    model: torch.nn.Module,
    active_by_layer: Mapping[int, Sequence[int]],
    train_items: Sequence[Mapping[str, Any]],
    step_batches: Sequence[Sequence[int]],
    device: torch.device,
    *,
    read_lr: float = PRIMARY_READ_LR,
    warmup_steps: int = 20,
    seed: int = 42,
    strict_fp32: bool = False,
    save_weights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train Rank-1 reads on a frozen binary mask (lambda = 0) with exact ``sp.full_order``
    batches and NO validation peeking or early stopping. Returns the final checkpoint only.
    """
    torch.manual_seed(seed)
    pdc.reset_rewire_reads(model, seed=seed)
    pdc.set_frozen_binary_mask(model, active_by_layer)
    if strict_fp32:
        pdc.set_strict_fp32()
    else:
        pdc.set_fp32_tf32()

    params = [
        p for n, p in model.named_parameters()
        if "rewire_" in n and not n.endswith("rewire_log_alpha") and p.requires_grad
    ]
    opt = torch.optim.AdamW(params, lr=read_lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, foreach=False)

    total_steps = len(step_batches)
    t0 = time.perf_counter()
    model.train()
    train_losses: list[float] = []
    for step, b_idxs in enumerate(step_batches, start=1):
        lr_now = read_lr * _schedule_mult(step, warmup_steps=warmup_steps, total_steps=total_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        rows = [train_items[i] for i in b_idxs]
        denom = sum(sum(1 for v in r["labels"][1:] if int(v) != -100) for r in rows)
        opt.zero_grad(set_to_none=True)
        b_loss = 0.0
        for r in rows:
            inp = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([r["labels"]], dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=False)
            logits_f32 = out.logits[..., :-1, :].float().contiguous().view(-1, out.logits.shape[-1])
            shifted = lbl[..., 1:].contiguous().view(-1)
            loss = F.cross_entropy(logits_f32, shifted, ignore_index=-100, reduction="sum") / denom
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite loss at step {step}")
            loss.backward()
            b_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step == 1 or step % 64 == 0 or step == total_steps:
            train_losses.append(round(b_loss, 6))

    wall_sec = time.perf_counter() - t0
    return {
        "final_snap": _snapshot_reads(model),
        "train_ce_checkpoints": train_losses,
        "total_steps": total_steps,
        "train_wall_sec": round(wall_sec, 2),
        "sec_per_step": round(wall_sec / max(total_steps, 1), 4),
    }


def _train_frozen_mask_grpo_distill(
    model: torch.nn.Module,
    active_by_layer: Mapping[int, Sequence[int]],
    teacher_adapter_dir: str | Path,
    train_stream: Sequence[Mapping[str, Any]],
    val_stream: Sequence[Mapping[str, Any]],
    step_batches: Sequence[Sequence[int]],
    device: torch.device,
    *,
    read_lr: float = PRIMARY_READ_LR,
    warmup_steps: int = 16,
    seed: int = 42,
    strict_fp32: bool = False,
    save_weights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a frozen K=4 mask strictly on ``train_stream`` under exact full-vocab Forward KL
    to Dense Offline-GRPO, then evaluate strictly in FP32 on held-out ``val_stream`` (no clamp!).
    """
    torch.manual_seed(seed)
    pdc.reset_rewire_reads(model, seed=seed)
    pdc.set_frozen_binary_mask(model, active_by_layer)
    if strict_fp32:
        pdc.set_strict_fp32()
    else:
        pdc.set_fp32_tf32()

    params = [
        p for n, p in model.named_parameters()
        if "rewire_" in n and not n.endswith("rewire_log_alpha") and p.requires_grad
    ]
    opt = torch.optim.AdamW(params, lr=read_lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0, foreach=False)
    total_steps = len(step_batches)

    t0 = time.perf_counter()
    model.train()
    for step, b_idxs in enumerate(step_batches, start=1):
        lr_now = read_lr * _schedule_mult(step, warmup_steps=warmup_steps, total_steps=total_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        rows = [train_stream[i] for i in b_idxs]
        denom = sum(sum(1 for v in r["labels"][1:] if int(v) != -100) for r in rows)
        opt.zero_grad(set_to_none=True)
        for r in rows:
            inp = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            sup_pos = [i for i, v in enumerate(r["labels"]) if v != -100 and i >= 1]
            pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
            with torch.no_grad(), pb.dense_lora_overlay(model, teacher_adapter_dir):
                t_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
                log_p_d = F.log_softmax(t_logits, dim=-1)
                p_d = log_p_d.exp()
                ent_d = -(p_d * log_p_d).sum(dim=-1)
            s_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
            log_p_s = F.log_softmax(s_logits, dim=-1)
            kl = (-(p_d * log_p_s).sum(dim=-1) - ent_d).sum() / denom
            if not torch.isfinite(kl):
                raise ValueError(f"non-finite KL at step {step}")
            kl.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    wall_sec = time.perf_counter() - t0
    final_snap = _snapshot_reads(model)
    if save_weights_path is not None:
        save_file(final_snap, str(save_weights_path))

    # Strict FP32 logits -> exact FP64 out-of-sample Forward-KL evaluation on held-out val_stream (no clamp!)
    pdc.set_strict_fp32()
    kl_base_sum, kl_sp_sum, tot_tok = 0.0, 0.0, 0
    model.eval()
    with torch.no_grad():
        for r in val_stream:
            inp = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            sup_pos = [i for i, v in enumerate(r["labels"]) if v != -100 and i >= 1]
            pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
            with pb.dense_lora_overlay(model, teacher_adapter_dir):
                t_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
                lp_d = F.log_softmax(t_logits.double(), dim=-1)
                p_d = lp_d.exp()
            with pdc.rewire_off(model):
                b_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
                kb = (p_d * (lp_d - F.log_softmax(b_logits.double(), dim=-1))).sum(dim=-1)
                if float(kb.min().item()) < -1e-7:
                    raise AssertionError(f"GRPO eval min kl_base={float(kb.min().item()):.3e} < -1e-7 on {r.get('id')}")
                kl_base_sum += float(kb.sum().item())
            s_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
            ks = (p_d * (lp_d - F.log_softmax(s_logits.double(), dim=-1))).sum(dim=-1)
            if float(ks.min().item()) < -1e-7:
                raise AssertionError(f"GRPO eval min kl_sparse={float(ks.min().item()):.3e} < -1e-7 on {r.get('id')}")
            kl_sp_sum += float(ks.sum().item())
            tot_tok += len(sup_pos)

    rec_pct = 100.0 * (kl_base_sum - kl_sp_sum) / max(kl_base_sum, 1e-12)
    return {
        "kl_recovery_pct": round(rec_pct, 3),
        "kl_base": round(kl_base_sum / max(tot_tok, 1), 6),
        "kl_sparse": round(kl_sp_sum / max(tot_tok, 1), 6),
        "train_wall_sec": round(wall_sec, 2),
        "sec_per_step": round(wall_sec / max(total_steps, 1), 4),
        "final_snap": final_snap,
    }


def _eval_frozen_snapshot_sft(
    model: torch.nn.Module,
    snap: Mapping[str, torch.Tensor],
    cand_survivors: Sequence[Mapping[str, Any]],
    *,
    val_items: Sequence[Mapping[str, Any]],
    val_tags: Sequence[Any],
    nll_base: Sequence[np.ndarray],
    nll_dense: Sequence[np.ndarray],
    ce_base: float,
    dense_gain: float,
    tot_tok: int,
    cohort150: Sequence[Mapping[str, Any]] | None,
    tokenizer: Any,
    device: torch.device,
    eval_batch_size: int,
    downs_cpu: Mapping[int, torch.Tensor],
    norm_w: torch.Tensor,
    w_u: torch.Tensor,
    rlens_j: Mapping[int, torch.Tensor] | None,
    id_to_str: Sequence[str] | None,
    responses_jsonl_path: Path | None = None,
    l0_ref_map: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, float]:
    """Evaluate a frozen-mask final checkpoint strictly in FP32 on untouched val128 + cohort150.

    Returns ``(metrics_dict, full_c150_eval_or_None, eval_wall_sec)``.
    """
    t0 = time.perf_counter()
    pdc.set_strict_fp32()
    _restore_reads(model, snap, device)
    model.config.use_cache = True
    model.eval()

    nll_sp = s1.compute_per_token_nll(model, val_items, device)
    ce_sp = float(sum(x.sum() for x in nll_sp) / tot_tok)
    ce_rec = 100.0 * (ce_base - ce_sp) / max(dense_gain, 1e-12)
    decomp = pdc.aggregate_token_gains(
        [{"g_dense": (nb - nd).tolist(), "g_sparse": (nb - ns).tolist(), "tags": tg}
         for nb, nd, ns, tg in zip(nll_base, nll_dense, nll_sp, val_tags)],
        n_bootstrap=2000, seed=42,
    )
    c150_eval = (
        pdc.eval_greedy_dual_fp32(
            model, cohort150, tokenizer, batch_size=eval_batch_size,
            strict_invariants=False, responses_jsonl_path=responses_jsonl_path,
        )
        if cohort150 else None
    )
    rlens_st = (
        pdc.compute_rlens_18probe_stats(cand_survivors, downs_cpu, norm_w, w_u, rlens_j, id_to_str)
        if (rlens_j is not None and id_to_str is not None) else None
    )
    subspace_align = None
    if l0_ref_map:
        subspace_align = {
            name: pdc.compute_subspace_alignment_to_l0(cand_survivors, ref_list, downs_cpu, rlens_j)
            for name, ref_list in l0_ref_map.items()
        }

    model.config.use_cache = False
    eval_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "eval_wall_sec": eval_sec,
        "val128_ce": round(ce_sp, 6),
        "ce_recovery_pct": round(ce_rec, 3),
        "cohort150_v3_acc": c150_eval["v3_acc"] if c150_eval else None,
        "cohort150_true_math_acc": c150_eval["true_math_acc"] if c150_eval else None,
        "cohort150_tokens_mean": c150_eval["tokens_mean"] if c150_eval else None,
        "collapsed_control": c150_eval["collapsed_control"] if c150_eval else False,
        "invariant_failures": c150_eval["invariant_failures"] if c150_eval else [],
        "rlens_18probe": rlens_st,
        "subspace_alignment_to_l0": subspace_align,
        "ce_decomposition_fine": decomp["fine"],
    }
    return metrics, c150_eval, eval_sec


def _compare_against_refs(
    l0_refs: Sequence[float],
    rand_vals: Sequence[float],
    *,
    descriptive_only: bool,
) -> dict[str, Any]:
    l0_mean = float(np.mean(l0_refs))
    rand_mean = float(np.mean(rand_vals))
    out: dict[str, Any] = {
        "l0_ref_values": [round(float(x), 3) for x in l0_refs],
        "l0_ref_mean": round(l0_mean, 3),
        "gap_pp_l0_minus_random": round(l0_mean - rand_mean, 3),
    }
    if descriptive_only:
        out["mann_whitney_one_sided_greater"] = None
        out["mann_whitney_two_sided"] = None
        out["statistical_note"] = "descriptive_only_n1_seed_requires_m20_for_exact_p_lt_0.05"
    else:
        out["mann_whitney_one_sided_greater"] = pdc.exact_mann_whitney_u_pvalue(
            l0_refs, rand_vals, alternative="greater"
        )
        out["mann_whitney_two_sided"] = pdc.exact_mann_whitney_u_pvalue(
            l0_refs, rand_vals, alternative="two-sided"
        )
    return out


def _summarize_subspace_alignment(draws: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    raw_c1, rl_c1, recs = [], [], []
    for d in draws:
        sa = d.get("subspace_alignment_to_l0")
        if not sa:
            continue
        r_vals = [v["raw_cos_theta1"] for v in sa.values() if v.get("raw_cos_theta1") is not None]
        l_vals = [v["rlens_cos_theta1"] for v in sa.values() if v.get("rlens_cos_theta1") is not None]
        if r_vals:
            raw_c1.append(float(max(r_vals)))
        if l_vals:
            rl_c1.append(float(max(l_vals)))
            recs.append(float(d["ce_recovery_pct"]))
    if not raw_c1 and not rl_c1:
        return None
    corr = None
    if len(rl_c1) >= 3 and np.std(rl_c1) > 1e-12 and np.std(recs) > 1e-12:
        corr = round(float(np.corrcoef(rl_c1, recs)[0, 1]), 4)
    return {
        "raw_cos_theta1_max_mean": round(float(np.mean(raw_c1)), 4) if raw_c1 else None,
        "raw_cos_theta1_max_max": round(float(np.max(raw_c1)), 4) if raw_c1 else None,
        "rlens_cos_theta1_max_mean": round(float(np.mean(rl_c1)), 4) if rl_c1 else None,
        "rlens_cos_theta1_max_max": round(float(np.max(rl_c1)), 4) if rl_c1 else None,
        "pearson_r_rlens_cos_vs_recovery": corr,
    }


def _summarize_tier(
    draws: Sequence[Mapping[str, Any]],
    reset_l0_refs: Sequence[float],
    hist_l0_refs: Sequence[float],
    *,
    descriptive_only: bool = False,
) -> dict[str, Any]:
    recs = [float(d["ce_recovery_pct"]) for d in draws]
    tms = [float(d["cohort150_true_math_acc"]) for d in draws if d.get("cohort150_true_math_acc") is not None]
    lens = [float(d["cohort150_tokens_mean"]) for d in draws if d.get("cohort150_tokens_mean") is not None]
    mu = float(np.mean(recs))
    sd = float(np.std(recs, ddof=1)) if len(recs) > 1 else 0.0
    return {
        "n_draws": len(draws),
        "ce_recovery_pct": {
            "mean": round(mu, 3),
            "std": round(sd, 3),
            "min": round(float(np.min(recs)), 3),
            "max": round(float(np.max(recs)), 3),
            "values": [round(x, 3) for x in recs],
        },
        "primary_vs_reset_l0": (
            _compare_against_refs(reset_l0_refs, recs, descriptive_only=descriptive_only)
            if reset_l0_refs else None
        ),
        "reference_vs_historical_l0": (
            _compare_against_refs(hist_l0_refs, recs, descriptive_only=descriptive_only)
            if hist_l0_refs else None
        ),
        "subspace_alignment_summary": _summarize_subspace_alignment(draws),
        "cohort150_true_math_acc": {
            "mean": round(float(np.mean(tms)), 4),
            "std": round(float(np.std(tms, ddof=1)) if len(tms) > 1 else 0.0, 4),
            "values": [round(x, 4) for x in tms],
        } if tms else None,
        "cohort150_tokens_mean": {
            "mean": round(float(np.mean(lens)), 2),
            "std": round(float(np.std(lens, ddof=1)) if len(lens) > 1 else 0.0, 2),
            "values": [round(x, 2) for x in lens],
        } if lens else None,
    }


def _carve_internal_dev_split(
    train_items: Sequence[Mapping[str, Any]],
    *,
    dev_size: int = 64,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition train-512 into (448 opt-train, 64 dev) so val128 is never touched."""
    if len(train_items) <= dev_size:
        raise ValueError(f"train_items ({len(train_items)}) must exceed dev_size ({dev_size})")
    order = list(range(len(train_items)))
    random.Random(seed).shuffle(order)
    dev_idxs = sorted(order[:dev_size])
    tr_idxs = sorted(order[dev_size:])
    return [dict(train_items[i]) for i in tr_idxs], [dict(train_items[i]) for i in dev_idxs]


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="Phase D Stage 3: Three-Arm Reset-L0 & Random-K Controls")
    ap.add_argument("--model-dir", default=pb.DEFAULT_PATHS["model_dir"])
    ap.add_argument("--artifacts-root", default="/workspace/neuron-audit/c-attribution")
    ap.add_argument("--config", help="Optional JSON overriding paths")
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-d/stage3_random_k")
    ap.add_argument("--regimes", default="gold,k2")
    ap.add_argument("--stages", default="arm_b,primary,lr_probe", help="Comma-separated: arm_b,primary,lr_probe")
    ap.add_argument("--order-json-gold", default=None)
    ap.add_argument("--order-json-k2", default=None)
    ap.add_argument("--include-grpo", action="store_true")
    ap.add_argument("--grpo-train-stream", default=None, help="REQUIRED with --include-grpo: out-of-sample PC-D1 512-q train stream")
    ap.add_argument("--m-layer", type=int, default=5)
    ap.add_argument("--m-norm", type=int, default=8)
    ap.add_argument("--m-grpo", type=int, default=5)
    ap.add_argument("--lr-probe-draws", type=int, default=3)
    ap.add_argument("--m-secondary", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--strict-fp32", action="store_true", help="Disable TF32 during Stage 3 training")
    ap.add_argument("--skip-lr-probe", action="store_true", help="Skip Option 2A internal 448/64 LR sensitivity check")
    ap.add_argument("--audit-strict-fp32", action="store_true", help="Run strict-FP32 audit on s43 Reset-L0 + 1 random draw")
    ap.add_argument("--max-projected-hours", type=float, default=0.0, help="If >0, stop cleanly after first Arm B timing probe if projected total exceeds cap")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]

    cfg = s1.build_default_config(args.model_dir, args.artifacts_root)
    cfg.update(DEFAULT_STAGE3_PATHS)
    if args.artifacts_root.rstrip("/") != "/workspace/neuron-audit/c-attribution":
        root = args.artifacts_root.rstrip("/")
        for k in ("train_gold_items", "train_k2_items", "cohort150_items"):
            cfg[k] = cfg[k].replace("/workspace/neuron-audit/c-attribution", root)
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v

    # --- Fast Startup Preflight (fails immediately on missing deps or paths!) ---
    req_paths: dict[str, Any] = {"model_dir": args.model_dir}
    if "gold" in regimes:
        req_paths.update({
            "train_gold_items": cfg["train_gold_items"],
            "val128_gold_items": cfg["val128_gold_items"],
            "dense_gold": cfg["dense_adapters"]["dense_gold"],
            "gold_r1_s42": cfg["sparse_arms"]["gold_r1_s42"]["ckpt_dir"],
            "gold_r1_s43": cfg["sparse_arms"]["gold_r1_s43"]["ckpt_dir"],
        })
        if args.order_json_gold:
            req_paths["order_json_gold"] = args.order_json_gold
    if "k2" in regimes:
        req_paths.update({
            "train_k2_items": cfg["train_k2_items"],
            "val128_k2_targets": cfg["val128_k2_targets"],
            "dense_k2": cfg["dense_adapters"]["dense_k2"],
            "k2_r1_s42": cfg["sparse_arms"]["k2_r1_s42"]["ckpt_dir"],
            "k2_r1_s43": cfg["sparse_arms"]["k2_r1_s43"]["ckpt_dir"],
        })
        if args.order_json_k2:
            req_paths["order_json_k2"] = args.order_json_k2
    if args.include_grpo:
        if not args.grpo_train_stream:
            raise ValueError(
                "--include-grpo requires --grpo-train-stream pointing to the out-of-sample "
                "512-question PC-D1 training stream (refusing to train on val128!)"
            )
        req_paths.update({
            "grpo_train_stream": args.grpo_train_stream,
            "grpo_val_stream": s1.DEFAULT_SHARED_BASE_STREAM if cfg.get("shared_base_stream") is None else cfg["shared_base_stream"],
            "distill_r2_ckpt": cfg.get("distill_r2_ckpt", s1.DEFAULT_DISTILL_R2_CKPT),
            "dense_offgrpo": cfg["dense_adapters"]["dense_offgrpo"],
        })
    pdc.preflight_check(req_paths, require_peft=True, allow_transformers_v5=args.allow_transformers_v5)

    # Hard leakage guard for GRPO before loading the model
    if args.include_grpo:
        grpo_val_path = Path(cfg.get("shared_base_stream", s1.DEFAULT_SHARED_BASE_STREAM))
        grpo_train_path = Path(args.grpo_train_stream)
        if grpo_train_path.resolve() == grpo_val_path.resolve():
            raise ValueError(f"GRPO leakage refused: train stream equals val stream ({grpo_train_path})")
        g_tr_ids = {str(it.get("id")) for it in _load_items(grpo_train_path)}
        g_va_ids = {str(it.get("id")) for it in _load_items(grpo_val_path)}
        overlap = sorted(g_tr_ids & g_va_ids)
        if overlap:
            raise ValueError(f"GRPO leakage refused: {len(overlap)} overlapping IDs between train & val streams (e.g. {overlap[:5]})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None}
    special_ids.update({pdc.DEFAULT_IM_END_ID, pdc.DEFAULT_ENDOFTEXT_ID})

    print(f"Loading model once in FP32 on {device} (strict_fp32={args.strict_fp32}) ...")
    pdc.set_strict_fp32()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.config.use_cache = False
    mods = rm.install(model, rank=1, seed=42, mask_init=1.0)
    down_norms = {int(m.layer): m.down_proj.weight.detach().float().cpu().norm(dim=0).numpy() for m in mods}
    downs_cpu = {int(m.layer): m.down_proj.weight.detach().float().cpu() for m in mods}

    rlens_j = None
    norm_w = model.model.norm.weight.detach().float().cpu()
    w_u = model.lm_head.weight.detach().float().cpu()
    id_to_str = None
    if cfg.get("rlens_pt") and Path(cfg["rlens_pt"]).is_file():
        rlens_j = torch.load(cfg["rlens_pt"], map_location="cpu", weights_only=False)["J"]
        id_to_str = [tokenizer.decode([i], skip_special_tokens=False) for i in range(w_u.shape[0])]

    cohort150 = _load_items(cfg["cohort150_items"]) if Path(cfg["cohort150_items"]).is_file() else None
    precision_label = "strict_fp32" if args.strict_fp32 else "fp32_tf32_train->strict_fp32_eval"
    any_scorer_invariant_failure = False
    timing_projected = False

    n_planned_sft_runs = len(regimes) * (
        (2 if "arm_b" in run_stages else 0)
        + ((args.m_layer + args.m_norm) if "primary" in run_stages else 0)
        + ((args.lr_probe_draws * len(LR_SWEEP_CANDIDATES)) if ("lr_probe" in run_stages and not args.skip_lr_probe) else 0)
    )

    summary_out: dict[str, Any] = {
        "env": pdc.runtime_env_info(precision_label),
        "primary_read_lr": PRIMARY_READ_LR,
        "epochs": args.epochs,
        "stages_requested": sorted(run_stages),
        "regimes": {},
    }

    regime_defs = {
        "gold": (
            cfg["train_gold_items"],
            cfg["val128_gold_items"],
            cfg["dense_adapters"]["dense_gold"],
            args.order_json_gold,
            [("s42", 42, cfg["sparse_arms"]["gold_r1_s42"]["ckpt_dir"]),
             ("s43", 43, cfg["sparse_arms"]["gold_r1_s43"]["ckpt_dir"])],
        ),
        "k2": (
            cfg["train_k2_items"],
            cfg["val128_k2_targets"],
            cfg["dense_adapters"]["dense_k2"],
            args.order_json_k2 or args.order_json_gold,
            [("s42", 42, cfg["sparse_arms"]["k2_r1_s42"]["ckpt_dir"]),
             ("s43", 43, cfg["sparse_arms"]["k2_r1_s43"]["ckpt_dir"])],
        ),
    }

    for regime in regimes:
        if regime not in regime_defs:
            continue
        tr_p, val_p, dense_dir, order_json, seed_specs = regime_defs[regime]
        train_items = _load_items(tr_p)
        val_items = _load_items(val_p)
        val_tags = [s1._response_slice_and_tags(it, tokenizer, special_ids)[3] for it in val_items]

        # Exact sealed sp.full_order / sp_k2.full_order_k2 shared identically across Arm B and ALL Arm C draws!
        step_batches, batch_order_source = _build_regime_step_batches(
            train_items, order_json, epochs=args.epochs, base_seed=42
        )

        seed_survivors: dict[str, list[dict[str, Any]]] = {}
        exclude_by_layer: dict[int, set[int]] = {}
        for s_lbl, _s_num, ckpt_dir in seed_specs:
            survs = _extract_survivors_from_ckpt(ckpt_dir, down_norms)
            seed_survivors[s_lbl] = survs
            for s in survs:
                exclude_by_layer.setdefault(int(s["layer"]), set()).add(int(s["idx"]))
        ref_surv = seed_survivors["s43"] if regime == "gold" else seed_survivors["s42"]

        pdc.set_strict_fp32()
        with pdc.rewire_off(model):
            nll_base = s1.compute_per_token_nll(model, val_items, device)
            with pb.dense_lora_overlay(model, dense_dir):
                nll_dense = s1.compute_per_token_nll(model, val_items, device)
        tot_tok = sum(len(x) for x in nll_base)
        ce_base = float(sum(x.sum() for x in nll_base) / tot_tok)
        ce_dense = float(sum(x.sum() for x in nll_dense) / tot_tok)
        dense_gain = ce_base - ce_dense

        # --- Arm B: Reset-L0 (both seeds, matched precision/recipe/order/history) ---
        reset_l0_records: dict[str, Any] = {}
        reset_l0_refs: list[float] = []
        for s_lbl, s_num, _ckpt_dir in seed_specs:
            r_dir = out_dir / "reset_l0" / f"{regime}_{s_lbl}"
            done_p = r_dir / "complete.json"
            sum_p = r_dir / "summary.json"
            if done_p.is_file() and sum_p.is_file():
                rec = json.loads(sum_p.read_text(encoding="utf-8"))
                reset_l0_records[s_lbl] = rec
                reset_l0_refs.append(float(rec["ce_recovery_pct"]))
                continue
            if "arm_b" not in run_stages:
                continue
            r_dir.mkdir(parents=True, exist_ok=True)
            survs = seed_survivors[s_lbl]
            active_map = _active_by_layer_from_survivors(survs)
            tr = _train_frozen_mask_sft(
                model, active_map, train_items, step_batches, device,
                read_lr=PRIMARY_READ_LR, seed=s_num, strict_fp32=args.strict_fp32,
            )
            # Save weights & config IMMEDIATELY after training (before eval!)
            save_file(tr["final_snap"], str(r_dir / "final_rewire_state.safetensors"))
            pdc.write_json_atomic(r_dir / "config.json", {
                "arm": "B_reset_l0", "regime": regime, "seed_label": s_lbl, "seed": s_num,
                "model_dir": args.model_dir, "active_by_layer": active_map,
                "read_lr": PRIMARY_READ_LR, "epochs": args.epochs, "total_steps": tr["total_steps"],
                "batch_order_source": batch_order_source, "precision_mode": precision_label,
                "scorer": "flexible-v3 + true_math",
            })
            metrics, c150_eval, eval_sec = _eval_frozen_snapshot_sft(
                model, tr["final_snap"], survs,
                val_items=val_items, val_tags=val_tags,
                nll_base=nll_base, nll_dense=nll_dense,
                ce_base=ce_base, dense_gain=dense_gain, tot_tok=tot_tok,
                cohort150=cohort150, tokenizer=tokenizer, device=device,
                eval_batch_size=args.eval_batch_size,
                downs_cpu=downs_cpu, norm_w=norm_w, w_u=w_u,
                rlens_j=rlens_j, id_to_str=id_to_str,
                responses_jsonl_path=r_dir / "cohort150_responses.jsonl",
                l0_ref_map=None,
            )
            if c150_eval and c150_eval.get("v3_ok_tm_miss", 0) > 0:
                any_scorer_invariant_failure = True
            rec = {
                "arm": "B_reset_l0", "regime": regime, "seed_label": s_lbl, "seed": s_num,
                "k_total": len(survs), "read_lr": PRIMARY_READ_LR, "epochs_run": args.epochs,
                "total_steps": tr["total_steps"], "batch_order_source": batch_order_source,
                "train_wall_sec": tr["train_wall_sec"], "sec_per_step": tr["sec_per_step"],
                **metrics,
            }
            pdc.write_json_atomic(sum_p, rec)
            if c150_eval:
                pdc.write_json_atomic(r_dir / "cohort150_greedy.json", c150_eval)
            pdc.write_json_atomic(done_p, {"complete": True})
            reset_l0_records[s_lbl] = rec
            reset_l0_refs.append(float(rec["ce_recovery_pct"]))
            print(
                f"  [Arm B reset_l0:{regime}/{s_lbl}] CE rec={rec['ce_recovery_pct']:.2f}% "
                f"({rec['sec_per_step']:.3f} s/step, eval={eval_sec:.1f}s)"
            )

            # First-run empirical timing projection & optional safety cap
            if not timing_projected:
                timing_projected = True
                per_run_sec = tr["train_wall_sec"] + eval_sec
                proj_hr = (per_run_sec * max(n_planned_sft_runs, 1)) / 3600.0
                proj = {
                    "measured_from": f"{regime}_{s_lbl}",
                    "sec_per_step": tr["sec_per_step"],
                    "train_wall_sec": tr["train_wall_sec"],
                    "eval_wall_sec": eval_sec,
                    "total_sec_per_run": round(per_run_sec, 2),
                    "planned_sft_runs": n_planned_sft_runs,
                    "projected_total_hours": round(proj_hr, 2),
                    "projected_cost_usd_at_1_80_hr": round(proj_hr * 1.80, 2),
                }
                pdc.write_json_atomic(out_dir / "timing_projection.json", proj)
                print(
                    f"  [Timing Gate] {tr['sec_per_step']:.3f} s/step -> ~{per_run_sec/60:.1f} min/run "
                    f"| {n_planned_sft_runs} runs = ~{proj_hr:.2f} hrs (~${proj['projected_cost_usd_at_1_80_hr']:.2f} @ $1.80/hr)"
                )
                if args.max_projected_hours > 0.0 and proj_hr > args.max_projected_hours:
                    print(
                        f"  [Timing Gate] Projected {proj_hr:.2f}h > --max-projected-hours "
                        f"{args.max_projected_hours:.2f}h; stopping cleanly after first Arm B run."
                    )
                    summary_out["stopped_by_timing_gate"] = proj
                    pdc.write_json_atomic(out_dir / "random_k_summary.json", summary_out)
                    return 0

        # --- Optional strict-FP32 audit (measures TF32 drift on BOTH discovered & random) ---
        strict_audit = None
        if args.audit_strict_fp32 and not args.strict_fp32 and "s43" in reset_l0_records:
            audit_path = out_dir / f"strict_fp32_audit_{regime}.json"
            if audit_path.is_file():
                strict_audit = json.loads(audit_path.read_text(encoding="utf-8"))
            else:
                s43_active = _active_by_layer_from_survivors(seed_survivors["s43"])
                tr_d = _train_frozen_mask_sft(
                    model, s43_active, train_items, step_batches, device,
                    read_lr=PRIMARY_READ_LR, seed=43, strict_fp32=True,
                )
                pdc.set_strict_fp32()
                _restore_reads(model, tr_d["final_snap"], device)
                ce_d_strict, _ = _eval_ce_strict_fp32(model, val_items, device)
                rand_mask = pdc.sample_random_k_mask(
                    ref_surv, down_norms, exclude_by_layer, tier="layer_norm_matched", draw_seed=1500
                )
                tr_r = _train_frozen_mask_sft(
                    model, rand_mask["active_by_layer"], train_items, step_batches, device,
                    read_lr=PRIMARY_READ_LR, seed=1500, strict_fp32=True,
                )
                pdc.set_strict_fp32()
                _restore_reads(model, tr_r["final_snap"], device)
                ce_r_strict, _ = _eval_ce_strict_fp32(model, val_items, device)
                strict_audit = {
                    "s43_reset_strict_fp32_ce": round(ce_d_strict, 6),
                    "s43_reset_strict_fp32_rec_pct": round(100.0 * (ce_base - ce_d_strict) / max(dense_gain, 1e-12), 3),
                    "s43_reset_tf32_rec_pct": reset_l0_records["s43"]["ce_recovery_pct"],
                    "rand_m0_strict_fp32_ce": round(ce_r_strict, 6),
                    "rand_m0_strict_fp32_rec_pct": round(100.0 * (ce_base - ce_r_strict) / max(dense_gain, 1e-12), 3),
                }
                pdc.write_json_atomic(audit_path, strict_audit)

        def _run_random_draw(tier: str, m_i: int, read_lr: float, draw_seed: int, tag: str) -> dict[str, Any]:
            nonlocal any_scorer_invariant_failure
            d_dir = out_dir / "draws" / f"{regime}_{tag}_m{m_i}"
            done_p = d_dir / "complete.json"
            sum_p = d_dir / "summary.json"
            if done_p.is_file() and sum_p.is_file():
                return json.loads(sum_p.read_text(encoding="utf-8"))
            d_dir.mkdir(parents=True, exist_ok=True)
            mask_info = pdc.sample_random_k_mask(
                ref_surv, down_norms, exclude_by_layer, tier=tier, draw_seed=draw_seed
            )
            tr = _train_frozen_mask_sft(
                model, mask_info["active_by_layer"], train_items, step_batches, device,
                read_lr=read_lr, seed=draw_seed, strict_fp32=args.strict_fp32,
            )
            # Save weights & config IMMEDIATELY after training (before eval!)
            save_file(tr["final_snap"], str(d_dir / "final_rewire_state.safetensors"))
            pdc.write_json_atomic(d_dir / "config.json", {
                "arm": f"C_{tag}", "regime": regime, "tier": tier, "draw_index": m_i,
                "draw_seed": draw_seed, "model_dir": args.model_dir, "mask": mask_info,
                "read_lr": read_lr, "epochs": args.epochs, "total_steps": tr["total_steps"],
                "batch_order_source": batch_order_source, "precision_mode": precision_label,
                "scorer": "flexible-v3 + true_math",
            })
            cand_surv = _survivors_from_active_map(mask_info["active_by_layer"])
            metrics, c150_eval, eval_sec = _eval_frozen_snapshot_sft(
                model, tr["final_snap"], cand_surv,
                val_items=val_items, val_tags=val_tags,
                nll_base=nll_base, nll_dense=nll_dense,
                ce_base=ce_base, dense_gain=dense_gain, tot_tok=tot_tok,
                cohort150=cohort150, tokenizer=tokenizer, device=device,
                eval_batch_size=args.eval_batch_size,
                downs_cpu=downs_cpu, norm_w=norm_w, w_u=w_u,
                rlens_j=rlens_j, id_to_str=id_to_str,
                responses_jsonl_path=d_dir / "cohort150_responses.jsonl",
                l0_ref_map=seed_survivors,
            )
            if c150_eval and c150_eval.get("v3_ok_tm_miss", 0) > 0:
                any_scorer_invariant_failure = True
            rec = {
                "arm": f"C_{tag}", "regime": regime, "tier": tier, "draw_index": m_i,
                "mask": mask_info, "read_lr": read_lr, "epochs_run": args.epochs,
                "total_steps": tr["total_steps"], "batch_order_source": batch_order_source,
                "train_wall_sec": tr["train_wall_sec"], "sec_per_step": tr["sec_per_step"],
                **metrics,
            }
            pdc.write_json_atomic(sum_p, rec)
            if c150_eval:
                pdc.write_json_atomic(d_dir / "cohort150_greedy.json", c150_eval)
            pdc.write_json_atomic(done_p, {"complete": True})
            tm_str = (
                f" | c150 TM={100*rec['cohort150_true_math_acc']:.2f}%"
                if rec["cohort150_true_math_acc"] is not None else ""
            )
            print(
                f"  [Arm C {regime}/{tag} m={m_i} lr={read_lr:.0e}] "
                f"CE rec={rec['ce_recovery_pct']:.2f}%{tm_str} ({rec['sec_per_step']:.3f} s/step, eval={eval_sec:.1f}s)"
            )
            return rec

        regime_res: dict[str, Any] = {
            "k_total": len(ref_surv),
            "batch_order_source": batch_order_source,
            "ce_base": round(ce_base, 6),
            "ce_dense": round(ce_dense, 6),
            "arm_a_historical_l0_recovery_pct": L0_REF_RECOVERY[regime],
            "arm_b_reset_l0": reset_l0_records,
            "strict_fp32_audit": strict_audit,
            "tiers": {},
            "lr_probe_dev64": None,
        }

        if "primary" in run_stages:
            for tier, n_draws, base_seed in (
                ("layer_matched", args.m_layer, 1000),
                ("layer_norm_matched", args.m_norm, 1500),
            ):
                tier_draws = [
                    _run_random_draw(tier, m_i, PRIMARY_READ_LR, base_seed + 17 * m_i, tier)
                    for m_i in range(n_draws)
                ]
                regime_res["tiers"][tier] = _summarize_tier(
                    tier_draws, reset_l0_refs, L0_REF_RECOVERY[regime], descriptive_only=False
                )

        if "lr_probe" in run_stages and not args.skip_lr_probe and args.lr_probe_draws > 0:
            probe_path = out_dir / f"lr_probe_dev64_{regime}.json"
            if probe_path.is_file():
                probe_info = json.loads(probe_path.read_text(encoding="utf-8"))
            else:
                opt_train, dev64 = _carve_internal_dev_split(train_items, dev_size=64, seed=2026)
                opt_batches, _ = _build_regime_step_batches(
                    opt_train, None, epochs=args.epochs, base_seed=2026
                )
                lr_rows: dict[str, list[float]] = {str(lr): [] for lr in LR_SWEEP_CANDIDATES}
                per_draw: list[dict[str, Any]] = []
                for p_i in range(args.lr_probe_draws):
                    p_seed = 5000 + 17 * p_i
                    p_mask = pdc.sample_random_k_mask(
                        ref_surv, down_norms, exclude_by_layer, tier="layer_norm_matched", draw_seed=p_seed
                    )
                    draw_ces: dict[str, float] = {}
                    for lr in LR_SWEEP_CANDIDATES:
                        tr_p = _train_frozen_mask_sft(
                            model, p_mask["active_by_layer"], opt_train, opt_batches, device,
                            read_lr=lr, seed=p_seed, strict_fp32=args.strict_fp32,
                        )
                        pdc.set_strict_fp32()
                        _restore_reads(model, tr_p["final_snap"], device)
                        dev_ce, _ = _eval_ce_strict_fp32(model, dev64, device)
                        lr_rows[str(lr)].append(round(dev_ce, 6))
                        draw_ces[str(lr)] = round(dev_ce, 6)
                        print(f"  [Option 2A dev64:{regime} draw={p_i} lr={lr:.0e}] dev64_ce={dev_ce:.4f}")
                    per_draw.append({"draw_index": p_i, "draw_seed": p_seed, "dev64_ce_by_lr": draw_ces})

                mean_by_lr = {str(lr): round(float(np.mean(lr_rows[str(lr)])), 6) for lr in LR_SWEEP_CANDIDATES}
                dev_best_lr = float(min(LR_SWEEP_CANDIDATES, key=lambda lr: mean_by_lr[str(lr)]))
                probe_info = {
                    "split": "internal_train_448_dev_64_seed_2026_val128_untouched",
                    "candidates": list(LR_SWEEP_CANDIDATES),
                    "n_probe_draws": args.lr_probe_draws,
                    "per_draw": per_draw,
                    "mean_dev64_ce_by_lr": mean_by_lr,
                    "dev_best_lr": dev_best_lr,
                    "differs_from_primary": abs(dev_best_lr - PRIMARY_READ_LR) > 1e-12,
                }
                pdc.write_json_atomic(probe_path, probe_info)
            regime_res["lr_probe_dev64"] = probe_info

            if probe_info["differs_from_primary"] and args.m_secondary > 0:
                sec_lr = float(probe_info["dev_best_lr"])
                print(f"  [Option 2A:{regime}] dev_best_lr={sec_lr:.0e} != 3e-3 -> running M={args.m_secondary} secondary arm")
                sec_draws = [
                    _run_random_draw(
                        "layer_norm_matched", m_i, sec_lr, 7000 + 17 * m_i, "layer_norm_matched_dev_lr"
                    )
                    for m_i in range(args.m_secondary)
                ]
                regime_res["tiers"]["layer_norm_matched_dev_lr"] = _summarize_tier(
                    sec_draws, reset_l0_refs, L0_REF_RECOVERY[regime], descriptive_only=False
                )

        summary_out["regimes"][regime] = regime_res

    # --- Optional GRPO (K=4, 1 seed, STRICTLY out-of-sample train vs val stream, descriptive only) ---
    if args.include_grpo:
        grpo_train_stream = _load_items(args.grpo_train_stream)
        grpo_val_stream = _load_items(cfg.get("shared_base_stream", s1.DEFAULT_SHARED_BASE_STREAM))
        grpo_ckpt = cfg.get("distill_r2_ckpt", s1.DEFAULT_DISTILL_R2_CKPT)
        grpo_surv = _extract_survivors_from_ckpt(grpo_ckpt, down_norms)
        excl_g: dict[int, set[int]] = {}
        for s in grpo_surv:
            excl_g.setdefault(int(s["layer"]), set()).add(int(s["idx"]))

        g_ep1, g_order_src = s2._load_epoch1_order(grpo_train_stream, None, base_seed=42)
        g_batches = s2._build_step_batches(grpo_train_stream, g_ep1, steps=320, examples_per_step=8, base_seed=42)

        # Arm B Reset-L0 on distill-r2 4n (resumable + saved weights!)
        gb_dir = out_dir / "grpo" / "reset_l0"
        if (gb_dir / "complete.json").is_file() and (gb_dir / "summary.json").is_file():
            g_reset_rec = json.loads((gb_dir / "summary.json").read_text(encoding="utf-8"))
        else:
            gb_dir.mkdir(parents=True, exist_ok=True)
            g_active = _active_by_layer_from_survivors(grpo_surv)
            g_reset = _train_frozen_mask_grpo_distill(
                model, g_active, cfg["dense_adapters"]["dense_offgrpo"],
                grpo_train_stream, grpo_val_stream, g_batches, device,
                read_lr=PRIMARY_READ_LR, seed=42, strict_fp32=args.strict_fp32,
                save_weights_path=gb_dir / "final_rewire_state.safetensors",
            )
            g_reset_rec = {k: v for k, v in g_reset.items() if k != "final_snap"}
            g_reset_rec.update({"batch_order_source": g_order_src, "train_stream": str(args.grpo_train_stream)})
            pdc.write_json_atomic(gb_dir / "config.json", {
                "arm": "B_reset_l0_grpo", "active_by_layer": g_active,
                "train_stream": str(args.grpo_train_stream),
                "val_stream": str(cfg.get("shared_base_stream", s1.DEFAULT_SHARED_BASE_STREAM)),
                "read_lr": PRIMARY_READ_LR, "steps": 320, "batch_order_source": g_order_src,
            })
            pdc.write_json_atomic(gb_dir / "summary.json", g_reset_rec)
            pdc.write_json_atomic(gb_dir / "complete.json", {"complete": True})
            print(f"  [Arm B reset_l0:grpo/s42] OOS KL rec={g_reset_rec['kl_recovery_pct']:.2f}%")

        g_draws = []
        for m_i in range(args.m_grpo):
            gd_dir = out_dir / "grpo" / "draws" / f"m{m_i}"
            if (gd_dir / "complete.json").is_file() and (gd_dir / "summary.json").is_file():
                g_draws.append(json.loads((gd_dir / "summary.json").read_text(encoding="utf-8")))
                continue
            gd_dir.mkdir(parents=True, exist_ok=True)
            draw_seed = 3000 + 17 * m_i
            mask_info = pdc.sample_random_k_mask(
                grpo_surv, down_norms, excl_g, tier="layer_norm_matched", draw_seed=draw_seed
            )
            res = _train_frozen_mask_grpo_distill(
                model, mask_info["active_by_layer"], cfg["dense_adapters"]["dense_offgrpo"],
                grpo_train_stream, grpo_val_stream, g_batches, device,
                read_lr=PRIMARY_READ_LR, seed=draw_seed, strict_fp32=args.strict_fp32,
                save_weights_path=gd_dir / "final_rewire_state.safetensors",
            )
            cand_surv = _survivors_from_active_map(mask_info["active_by_layer"])
            align = pdc.compute_subspace_alignment_to_l0(cand_surv, grpo_surv, downs_cpu, rlens_j)
            rec_g = {
                "draw_index": m_i, "mask": mask_info,
                "ce_recovery_pct": res["kl_recovery_pct"],
                "kl_base": res["kl_base"], "kl_sparse": res["kl_sparse"],
                "train_wall_sec": res["train_wall_sec"], "sec_per_step": res["sec_per_step"],
                "subspace_alignment_to_l0": {"distill_r2": align},
            }
            pdc.write_json_atomic(gd_dir / "config.json", {
                "arm": "C_grpo_random", "draw_index": m_i, "draw_seed": draw_seed,
                "mask": mask_info, "train_stream": str(args.grpo_train_stream),
                "val_stream": str(cfg.get("shared_base_stream", s1.DEFAULT_SHARED_BASE_STREAM)),
                "read_lr": PRIMARY_READ_LR, "steps": 320, "batch_order_source": g_order_src,
            })
            pdc.write_json_atomic(gd_dir / "summary.json", rec_g)
            pdc.write_json_atomic(gd_dir / "complete.json", {"complete": True})
            g_draws.append(rec_g)
            print(f"  [Arm C grpo/layer_norm_matched m={m_i}] OOS KL rec={res['kl_recovery_pct']:.2f}%")

        summary_out["regimes"]["grpo"] = {
            "train_stream": str(args.grpo_train_stream),
            "val_stream": str(cfg.get("shared_base_stream", s1.DEFAULT_SHARED_BASE_STREAM)),
            "arm_a_historical_l0_kl_recovery_pct": L0_REF_RECOVERY["grpo"],
            "arm_b_reset_l0": g_reset_rec,
            "tiers": {
                "layer_norm_matched": _summarize_tier(
                    g_draws,
                    [float(g_reset_rec["kl_recovery_pct"])],
                    L0_REF_RECOVERY["grpo"],
                    descriptive_only=True,
                )
            },
        }

    out_json = out_dir / "random_k_summary.json"
    pdc.write_json_atomic(out_json, summary_out)
    print(f"\nWrote {out_json}")
    if any_scorer_invariant_failure:
        print("ERROR: At least one evaluation triggered v3_ok_tm_miss > 0; exiting with code 2.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
