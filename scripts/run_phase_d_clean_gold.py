"""Phase D Stage 2: Clean-Gold Counterfactual (Deterministic Markup Stripping).

Isolates the GSM8K markup imitation tax (``<<...>>`` calculator tags and ``####`` delimiter)
from human phrasing/terseness without LLM rewriting:
  - Stage 2a (``gate``)  : Strict FP32 Base NLL data gate across Raw Gold, Clean-Gold-NoCalc,
                           and 3 candidate Clean-Gold-Plain closings; picks lowest-NLL closing;
                           dumps 10 side-by-side diffs to ``sample_diffs.txt``.
  - Stage 2b (``dense``) : Strict FP32 Rank-1 LoRA (196 projections, 64 steps, bs=8, lr=1e-4)
                           on BOTH ``nocalc`` and ``plain`` -> val128 CE, lambda_clean, and
                           dual (flexible-v3 + True-Math) greedy eval on val128 & cohort150.
  - Stage 2c (``sparse``): FP32+TF32 (default, or ``--strict-fp32``) Sparse L0 rewiring
                           using sealed ``pilot_eval.rewire_module.RewireMLP``
                           (1024 steps, read_lr=3e-3, mask_lr=0.10, freeze@960, lambda_clean),
                           followed by strict FP32 val128 CE, Stage-1 CE decomp, dual greedy
                           eval (val128 & cohort150), R-Lens 18-probe max|z|, layer depth %,
                           and Phase-B1 activation shifts on shared base tokens.

Usage on A100 Pod:
  python scripts/run_phase_d_clean_gold.py \\
    --model-dir /workspace/neuron-audit/inputs/models/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \\
    --train-items /workspace/neuron-audit/c-attribution/.../training.items.json \\
    --val-items /workspace/neuron-audit/c-attribution/.../validation.items.json \\
    --cohort150-items /workspace/neuron-audit/c-attribution/.../evaluation.items.json \\
    --out-dir /workspace/neuron-audit/c-attribution/phase-d/stage2_clean_gold \\
    --stages gate,dense,sparse --sparse-variant plain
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
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import hard_concrete as hc  # noqa: E402
from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import rewire_module as rm  # noqa: E402
from pilot_eval import sft as sft_spec  # noqa: E402
from pilot_eval import sft_backend as sb  # noqa: E402
from pilot_eval import sparse_rewiring_plan as sp  # noqa: E402
from scripts import run_phase_b_causal_suite as pb  # noqa: E402
from scripts import run_phase_d_ce_decomp as s1  # noqa: E402

REF_GOLD_DELTA_CE: float = 0.1777  # Untuned 0.5728 - Dense Gold 0.3951
REF_GOLD_LAMBDA: float = 6.0e-4


def _load_list(path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected non-empty JSON list")
    return [dict(x) for x in items]


def _load_epoch1_order(
    train_items: Sequence[Mapping[str, Any]],
    order_json: str | None,
    *,
    base_seed: int = 42,
) -> tuple[list[str], str]:
    """Load epoch-1 example ID order strictly from ``order_json`` (raises if invalid),
    or deterministically shuffle with ``random.Random(base_seed)`` when omitted.
    """
    training_ids = [str(it["id"]) for it in train_items]
    if order_json is not None:
        p = Path(order_json)
        if not p.is_file():
            raise FileNotFoundError(f"order_json not found: {order_json}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            seq = raw.get("batches") or raw.get("order") or raw.get("steps") or []
        else:
            seq = raw
        if not seq:
            raise ValueError(f"order_json {order_json} is empty")
        if isinstance(seq[0], str):
            epoch1_ids = [str(x) for x in seq]
        elif isinstance(seq[0], list):
            epoch1_ids = [str(x) for b in seq for x in b]
        else:
            raise ValueError(f"order_json {order_json}: unsupported element type {type(seq[0])}")
        if sorted(epoch1_ids) != sorted(training_ids):
            raise ValueError(
                f"order_json {order_json} is not a permutation of training_ids "
                f"(got {len(epoch1_ids)} vs {len(training_ids)})"
            )
        return epoch1_ids, f"order_json:{order_json}"
    shuffled = list(training_ids)
    random.Random(base_seed).shuffle(shuffled)
    return shuffled, f"seed{base_seed}_fallback"


def _build_step_batches(
    train_items: Sequence[Mapping[str, Any]],
    epoch1_ids: Sequence[str],
    *,
    steps: int,
    examples_per_step: int = 8,
    base_seed: int = 42,
) -> list[list[int]]:
    """Build exact sealed multi-epoch step batches via ``sparse_rewiring_plan.full_order``."""
    training_ids = [str(it["id"]) for it in train_items]
    id_to_idx = {tid: i for i, tid in enumerate(training_ids)}
    id_batches = sp.full_order(
        training_ids, epoch1_ids, steps=steps, examples_per_step=examples_per_step, base_seed=base_seed
    )
    return [[id_to_idx[tid] for tid in b] for b in id_batches]


@torch.no_grad()
def _mean_ce(model: torch.nn.Module, items: Sequence[Mapping[str, Any]], device: torch.device) -> tuple[float, int]:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for it in items:
        inp = torch.tensor([[int(x) for x in it["input_ids"]]], dtype=torch.long, device=device)
        labels = [int(x) for x in it["labels"]]
        sup_pos = [i for i, v in enumerate(labels) if v != -100 and i >= 1]
        logits = model(input_ids=inp, use_cache=False).logits[0].float()
        pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
        tgt = torch.tensor([labels[i] for i in sup_pos], dtype=torch.long, device=device)
        nll = F.cross_entropy(logits.index_select(0, pred_pos), tgt, reduction="sum")
        total_nll += float(nll.item())
        total_tok += len(sup_pos)
    return total_nll / max(total_tok, 1), total_tok


def _run_stage_2a_gate(
    model_dir: str,
    raw_train: Sequence[Mapping[str, Any]],
    raw_val: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    gate_path = out_dir / "data_gate.json"
    if gate_path.is_file():
        print(f"[2a gate] Reusing existing {gate_path}")
        return json.loads(gate_path.read_text(encoding="utf-8"))

    pdc.set_strict_fp32()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.eval()

    raw_ce, raw_tok = _mean_ce(model, raw_val, device)
    nocalc_val = pdc.build_clean_gold_items(raw_val, tokenizer, mode="nocalc")
    nocalc_ce, nocalc_tok = _mean_ce(model, nocalc_val, device)

    # Select the plain closing template on train-512 Base NLL (zero val128 selection!)
    plain_candidates: list[dict[str, Any]] = []
    for tmpl in pdc.CLEAN_CLOSING_CANDIDATES:
        pt = pdc.build_clean_gold_items(raw_train, tokenizer, mode="plain", closing_template=tmpl)
        tr_ce, tr_tok = _mean_ce(model, pt, device)
        plain_candidates.append({
            "closing_template": tmpl,
            "train512_base_ce": round(tr_ce, 6),
            "train512_total_tokens": tr_tok,
            "train512_mean_len": round(tr_tok / len(pt), 2),
        })

    best_plain = min(plain_candidates, key=lambda r: r["train512_base_ce"])
    best_tmpl = best_plain["closing_template"]

    # Validate 100% of train-512 & val128 items and measure val128 Base NLL read-only
    plain_val = pdc.build_clean_gold_items(raw_val, tokenizer, mode="plain", closing_template=best_tmpl)
    plain_val_ce, plain_val_tok = _mean_ce(model, plain_val, device)
    raw_train_ce, raw_train_tok = _mean_ce(model, raw_train, device)
    nocalc_train = pdc.build_clean_gold_items(raw_train, tokenizer, mode="nocalc")
    nocalc_train_ce, nocalc_train_tok = _mean_ce(model, nocalc_train, device)
    plain_train = pdc.build_clean_gold_items(raw_train, tokenizer, mode="plain", closing_template=best_tmpl)

    # Dump 10 side-by-side diffs for manual audit
    diff_lines: list[str] = []
    for rec_r, rec_n, rec_p in list(zip(raw_train, nocalc_train, plain_train))[:10]:
        diff_lines.append(f"=== {rec_r['id']} ===")
        diff_lines.append(f"[RAW   ] {rec_r['gold']}")
        diff_lines.append(f"[NOCALC] {rec_n['cleaned_gold']}")
        diff_lines.append(f"[PLAIN ] {rec_p['cleaned_gold']}")
        diff_lines.append("")
    (out_dir / "sample_diffs.txt").write_text("\n".join(diff_lines), encoding="utf-8")

    summary = {
        "env": pdc.runtime_env_info("strict_fp32"),
        "closing_selection_split": "train-512",
        "selected_plain_closing": best_tmpl,
        "raw_gold": {
            "train512_base_ce": round(raw_train_ce, 6), "train512_mean_len": round(raw_train_tok / len(raw_train), 2),
            "val128_base_ce": round(raw_ce, 6), "val128_total_tokens": raw_tok, "val128_mean_len": round(raw_tok / len(raw_val), 2),
        },
        "nocalc": {
            "train512_base_ce": round(nocalc_train_ce, 6), "train512_mean_len": round(nocalc_train_tok / len(nocalc_train), 2),
            "val128_base_ce": round(nocalc_ce, 6), "val128_total_tokens": nocalc_tok, "val128_mean_len": round(nocalc_tok / len(nocalc_val), 2),
        },
        "plain_selected": {
            "val128_base_ce": round(plain_val_ce, 6), "val128_total_tokens": plain_val_tok, "val128_mean_len": round(plain_val_tok / len(plain_val), 2),
        },
        "plain_candidates": plain_candidates,
        "train_integrity": {"nocalc_ok": len(nocalc_train), "plain_ok": len(plain_train)},
    }
    pdc.write_json_atomic(gate_path, summary)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[2a gate] raw_ce={raw_ce:.4f} | nocalc_ce={nocalc_ce:.4f} | best_plain={best_tmpl!r} (train512={best_plain['train512_base_ce']:.4f}, val128={plain_val_ce:.4f})")
    return summary


def _train_dense_lora_variant(
    variant: str,
    model_dir: str,
    train_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    cohort150_items: Sequence[Mapping[str, Any]] | None,
    batch_order: Sequence[Sequence[int]],
    tokenizer: Any,
    out_dir: Path,
    device: torch.device,
    *,
    batch_order_source: str = "unspecified",
    seed: int = 42,
    eval_batch_size: int = 16,
    skip_greedy_eval: bool = False,
) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    v_dir = out_dir / f"dense_{variant}"
    sum_path = v_dir / "summary.json"
    if (v_dir / "complete.json").is_file() and sum_path.is_file():
        print(f"[2b dense:{variant}] Already complete, skipping.")
        return json.loads(sum_path.read_text(encoding="utf-8"))

    # Exact sealed Gold Dense SFT recipe (pilot_eval/sft.py:15-19: beta2=0.999, CONSTANT lr=1e-4, no warmup)
    opt_cfg = sft_spec.optimizer_settings()
    lr = float(opt_cfg["learning_rate"])
    beta1 = float(opt_cfg["beta1"])
    beta2 = float(opt_cfg["beta2"])
    eps = float(opt_cfg["epsilon"])
    weight_decay = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["max_grad_norm"])

    v_dir.mkdir(parents=True, exist_ok=True)
    pdc.set_strict_fp32()
    torch.manual_seed(seed)

    base = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    base.config.use_cache = False
    target_names = sorted(
        name for name, mod in base.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=1, lora_alpha=1, lora_dropout=0.0, target_modules=target_names,
            bias="none", task_type="CAUSAL_LM", init_lora_weights=True,
        ),
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ce_base, val_tok = _mean_ce(model, val_items, device)  # Note: LoRA B=0 at step 0 -> exact base CE
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=weight_decay, foreach=False
    )
    total_steps = len(batch_order)

    model.train()
    step_logs: list[dict[str, Any]] = []
    for step_idx, b_idxs in enumerate(batch_order, start=1):
        # Constant LR schedule matching sealed pilot_eval/sft.py (no warmup, no cosine decay)
        for pg in opt.param_groups:
            pg["lr"] = lr
        rows = [train_items[i] for i in b_idxs]
        denom = sum(sum(1 for v in r["labels"][1:] if int(v) != -100) for r in rows)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for r in rows:
            inp = torch.tensor([[int(x) for x in r["input_ids"]]], dtype=torch.long, device=device)
            lbl = torch.tensor([[int(x) for x in r["labels"]]], dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=False)
            loss = sb.completion_loss(out, lbl, num_items_in_batch=denom)
            loss.backward()
            loss_val += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        opt.step()
        step_logs.append({"step": step_idx, "lr": lr, "train_ce": round(loss_val, 6)})

    # Save adapter & config IMMEDIATELY after training and BEFORE greedy eval
    ckpt_dir = v_dir / "checkpoints" / f"checkpoint-{total_steps}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    (v_dir / "steps.jsonl").write_text("\n".join(json.dumps(x) for x in step_logs) + "\n", encoding="utf-8")
    pdc.write_json_atomic(v_dir / "config.json", {
        "stage": f"phase_d_stage2b_dense_{variant}",
        "model_dir": model_dir,
        "adapter_dir": str(ckpt_dir),
        "optimizer": opt_cfg,
        "seed": seed,
        "batch_order_source": batch_order_source,
        "steps": total_steps,
        "precision_mode": "strict_fp32",
        "scorer": "flexible-v3 + true_math",
    })

    # Strict FP32 evaluations
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    ce_dense, _ = _mean_ce(model, val_items, device)
    delta_ce = ce_base - ce_dense
    lambda_clean = REF_GOLD_LAMBDA * (delta_ce / REF_GOLD_DELTA_CE) if delta_ce > 0 else REF_GOLD_LAMBDA

    val_eval = None
    c150_eval = None
    if not skip_greedy_eval:
        val_eval = pdc.eval_greedy_dual_fp32(
            model, val_items, tokenizer, batch_size=eval_batch_size,
            responses_jsonl_path=v_dir / "val128_responses.jsonl", strict_invariants=False,
        )
        c150_eval = (
            pdc.eval_greedy_dual_fp32(
                model, cohort150_items, tokenizer, batch_size=eval_batch_size,
                responses_jsonl_path=v_dir / "cohort150_responses.jsonl", strict_invariants=False,
            )
            if cohort150_items else None
        )

    summary = {
        "variant": variant,
        "env": pdc.runtime_env_info("strict_fp32"),
        "batch_order_source": batch_order_source,
        "steps": total_steps,
        "lr": lr,
        "betas": [beta1, beta2],
        "scheduler": opt_cfg["scheduler"],
        "seed": seed,
        "val128_base_ce": round(ce_base, 6),
        "val128_dense_ce": round(ce_dense, 6),
        "val128_delta_ce": round(delta_ce, 6),
        "val128_total_tokens": val_tok,
        "lambda_clean_headroom_scaled": float(f"{lambda_clean:.8e}"),
        "adapter_dir": str(ckpt_dir),
        "val128_greedy": {k: v for k, v in val_eval.items() if k != "per_item"} if val_eval else None,
        "cohort150_greedy": {k: v for k, v in c150_eval.items() if k != "per_item"} if c150_eval else None,
    }
    if val_eval:
        pdc.write_json_atomic(v_dir / "val128_greedy.json", val_eval)
    if c150_eval:
        pdc.write_json_atomic(v_dir / "cohort150_greedy.json", c150_eval)
    pdc.write_json_atomic(sum_path, summary)
    pdc.write_json_atomic(v_dir / "complete.json", {"complete": True, "variant": variant})

    del model, base, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if val_eval:
        print(
            f"[2b dense:{variant}] ΔCE={delta_ce:.4f} | λ_clean={lambda_clean:.3e} | "
            f"val128 TM={100*val_eval['true_math_acc']:.2f}% (len={val_eval['tokens_mean']:.1f})"
        )
    else:
        print(f"[2b dense:{variant}] ΔCE={delta_ce:.4f} (greedy eval skipped)")
    return summary


def _compute_b1_activation_shifts_clean(
    model: torch.nn.Module,
    survivors: Sequence[Mapping[str, Any]],
    stream_items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    special_ids: set[int],
    device: torch.device,
) -> dict[str, Any]:
    """Quick Phase-B1 activation shift summary on the 28,152 shared base tokens."""
    if not survivors or not stream_items:
        return {}
    by_layer: dict[int, list[int]] = {}
    for s in survivors:
        by_layer.setdefault(int(s["layer"]), []).append(int(s["idx"]))

    mods_by_l = {int(m.layer): m for m in rm.modules(model)}
    sums: dict[tuple[int, int, str], float] = {}
    cnts: dict[str, int] = {"formatting_delim": 0, "numeric_op": 0, "reasoning_prose": 0}

    with torch.no_grad():
        for it in stream_items:
            inp_list = [int(x) for x in it["input_ids"]]
            lbl_list = [int(x) for x in it["labels"]]
            sup_pos = [i for i, v in enumerate(lbl_list) if v != -100 and i >= 1]
            resp_ids = [lbl_list[i] for i in sup_pos]
            tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in resp_ids]
            tags = pdc.classify_response_tokens(resp_ids, tok_strs, special_ids=special_ids)
            coarse_arr = [t["coarse"] for t in tags]
            for c in coarse_arr:
                cnts[c] += 1

            inp = torch.tensor([inp_list], dtype=torch.long, device=device)
            pos_t = torch.tensor(sup_pos, dtype=torch.long, device=device)

            acts_base: dict[int, torch.Tensor] = {}
            acts_sp: dict[int, torch.Tensor] = {}
            hooks = []

            def _make_cap(store: dict[int, torch.Tensor], L: int, idxs: list[int]):
                idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
                def _hook(_mod, inputs):
                    x = inputs[0]  # [1, seq, intermediate]
                    store[L] = x[0].index_select(0, pos_t).index_select(1, idx_t).float().cpu()
                return _hook

            for L, idxs in by_layer.items():
                hooks.append(mods_by_l[L].down_proj.register_forward_pre_hook(_make_cap(acts_base, L, idxs)))
            with pdc.rewire_off(model):
                model(input_ids=inp, use_cache=False)
            for h in hooks:
                h.remove()

            hooks = []
            for L, idxs in by_layer.items():
                hooks.append(mods_by_l[L].down_proj.register_forward_pre_hook(_make_cap(acts_sp, L, idxs)))
            model(input_ids=inp, use_cache=False)
            for h in hooks:
                h.remove()

            for L, idxs in by_layer.items():
                diff = (acts_sp[L] - acts_base[L]).abs().numpy()  # [T, k_L]
                for col_i, n_idx in enumerate(idxs):
                    for t_i, cat in enumerate(coarse_arr):
                        key = (L, n_idx, cat)
                        sums[key] = sums.get(key, 0.0) + float(diff[t_i, col_i])

    per_n_fmt, per_n_num, per_n_prose = [], [], []
    for s in survivors:
        L, n_idx = int(s["layer"]), int(s["idx"])
        per_n_fmt.append(sums.get((L, n_idx, "formatting_delim"), 0.0) / max(cnts["formatting_delim"], 1))
        per_n_num.append(sums.get((L, n_idx, "numeric_op"), 0.0) / max(cnts["numeric_op"], 1))
        per_n_prose.append(sums.get((L, n_idx, "reasoning_prose"), 0.0) / max(cnts["reasoning_prose"], 1))
    m_fmt = float(np.mean(per_n_fmt))
    m_num = float(np.mean(per_n_num))
    m_prose = float(np.mean(per_n_prose))
    return {
        "token_counts": cnts,
        "mean_abs_delta_formatting_delim": round(m_fmt, 4),
        "mean_abs_delta_numeric_op": round(m_num, 4),
        "mean_abs_delta_reasoning_prose": round(m_prose, 4),
        "delim_to_prose_ratio": round(m_fmt / max(m_prose, 1e-9), 4),
    }


def _run_sparse_l0_loop(
    model: torch.nn.Module,
    mods: Sequence[Any],
    cache: Any,
    train_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    step_batches: Sequence[Sequence[int]],
    device: torch.device,
    *,
    variant: str,
    l0_lambda: float,
    total_steps: int,
    freeze_step: int,
    read_lr: float,
    mask_lr: float,
    warmup_steps: int,
    strict_fp32: bool,
    s_dir: Path,
    model_dir: str = "",
    batch_order_source: str = "unspecified",
    seed: int = 42,
) -> dict[str, Any]:
    """Core Stage 2c Sparse L0 training loop (extracted so CPU contract tests can exercise freeze_step)."""
    layer_shapes = {m.layer: (m.intermediate_size,) for m in mods}
    read_params, mask_params = [], []
    for name, p in model.named_parameters():
        if "rewire_" in name:
            (mask_params if name.endswith("rewire_log_alpha") else read_params).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": read_params, "lr": read_lr, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.0},
            {"params": mask_params, "lr": mask_lr, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.0},
        ],
        foreach=False,
    )

    s_dir.mkdir(parents=True, exist_ok=True)
    hardening_info: dict[str, Any] = {}
    step_logs: list[dict[str, Any]] = []
    sec_per_step_first10: float | None = None
    t_train_start = time.perf_counter()
    model.train()

    for step in range(1, total_steps + 1):
        if total_steps > warmup_steps:
            mult = float(sp.lr_multiplier(step, warmup=warmup_steps, total=total_steps))
        else:
            mult = 1.0 if total_steps <= 1 else 0.5 * (1.0 + math.cos(math.pi * (step - 1) / (total_steps - 1)))
        opt.param_groups[0]["lr"] = read_lr * mult
        opt.param_groups[1]["lr"] = (mask_lr * mult) if step <= freeze_step else 0.0

        b_idxs = step_batches[(step - 1) % len(step_batches)]
        rows = [train_items[i] for i in b_idxs]
        denom = sum(sum(1 for v in r["labels"][1:] if int(v) != -100) for r in rows)

        boundaries = cache.begin_step(step, len(rows))
        opt.zero_grad(set_to_none=True)
        ce_val = 0.0
        for g_start, g_end in boundaries:
            if not cache.frozen:
                cache.draw_group(layer_shapes, dtype=torch.float32)
            for idx in range(g_start, g_end):
                r = rows[idx]
                inp = torch.tensor([[int(x) for x in r["input_ids"]]], dtype=torch.long, device=device)
                lbl = torch.tensor([[int(x) for x in r["labels"]]], dtype=torch.long, device=device)
                out = model(input_ids=inp, use_cache=False)
                logits_f32 = out.logits[..., :-1, :].float().contiguous().view(-1, out.logits.shape[-1])
                shifted = lbl[..., 1:].contiguous().view(-1)
                ce_loss = F.cross_entropy(logits_f32, shifted, ignore_index=-100, reduction="sum") / denom
                if not torch.isfinite(ce_loss):
                    raise ValueError(f"non-finite CE at step {step}")
                ce_loss.backward()
                ce_val += float(ce_loss.item())

        if not cache.frozen and step <= freeze_step:
            exp_sum = sum(hc.expected_active(m.rewire_log_alpha) for m in mods)
            l0_loss = l0_lambda * exp_sum
            l0_loss.backward()

        cache.clear()
        torch.nn.utils.clip_grad_norm_(read_params, 1.0)
        opt.step()

        if step == 10:
            sec_per_step_first10 = round((time.perf_counter() - t_train_start) / 10.0, 4)
            print(f"  [sparse:{variant}] measured timing (first 10 steps): {sec_per_step_first10:.3f} s/step")

        if step == 1 or step % 32 == 0 or step == freeze_step or step == total_steps:
            with torch.no_grad():
                las = torch.cat([m.rewire_log_alpha.detach().float() for m in mods])
                nz = int((hc.deterministic_gate(las) > 0.0).sum().item())
                med_la = float(las.median().item())
                exp_n = float(hc.expected_active(las).item())
            step_logs.append({
                "step": step, "nz": nz, "exp_act": round(exp_n, 2),
                "med_log_alpha": round(med_la, 3), "train_ce": round(ce_val, 5),
                "l0_mult_active": step <= freeze_step, "lr_mult": round(mult, 5),
            })
            print(f"  [sparse:{variant}] step {step:4d}/{total_steps} | nz={nz:6d} exp={exp_n:8.1f} med_la={med_la:6.2f} ce={ce_val:.4f}")

        if step == freeze_step:
            model.eval()
            pdc.set_strict_fp32()
            # CRITICAL P0 FIX: swap to deterministic gate BEFORE ce_before (cache.clear() already ran!)
            rm.set_gate(model, None)
            ce_before, _ = _mean_ce(model, val_items, device)
            for m in mods:
                hc.freeze_log_alpha(m.rewire_log_alpha)
            cache.freeze()
            ce_after, _ = _mean_ce(model, val_items, device)
            hardening_info = {
                "freeze_step": freeze_step,
                "val_ce_before_fp32": round(ce_before, 6),
                "val_ce_after_fp32": round(ce_after, 6),
                "hardening_delta_ce": round(ce_after - ce_before, 6),
            }
            pdc.write_json_atomic(s_dir / "hardening.json", hardening_info)
            if not strict_fp32:
                pdc.set_fp32_tf32()
            model.train()

    total_train_sec = round(time.perf_counter() - t_train_start, 2)

    # Save weights, step log, and config IMMEDIATELY after training (before any eval or assertion!)
    rewire_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items() if "rewire_" in k}
    save_file(rewire_sd, str(s_dir / "rewire_state.safetensors"))
    (s_dir / "steps.jsonl").write_text("\n".join(json.dumps(x) for x in step_logs) + "\n", encoding="utf-8")
    pdc.write_json_atomic(s_dir / "config.json", {
        "stage": f"phase_d_stage2c_sparse_{variant}",
        "model_dir": model_dir,
        "batch_order_source": batch_order_source,
        "seed": seed,
        "l0_lambda": l0_lambda,
        "read_lr": read_lr,
        "mask_lr": mask_lr,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "freeze_step": freeze_step,
        "precision_mode": "strict_fp32" if strict_fp32 else "fp32_tf32_train->strict_fp32_eval",
        "scorer": "flexible-v3 + true_math",
    })
    return {
        "hardening": hardening_info,
        "sec_per_step_first10": sec_per_step_first10,
        "total_train_sec": total_train_sec,
        "step_logs": step_logs,
    }


def _train_sparse_clean_variant(
    variant: str,
    model_dir: str,
    train_items: Sequence[Mapping[str, Any]],
    val_items: Sequence[Mapping[str, Any]],
    cohort150_items: Sequence[Mapping[str, Any]] | None,
    dense_summary: Mapping[str, Any],
    step_batches: Sequence[Sequence[int]],
    tokenizer: Any,
    out_dir: Path,
    device: torch.device,
    *,
    batch_order_source: str = "unspecified",
    rlens_pt: str | None = None,
    shared_base_stream: str | None = None,
    total_steps: int = 1024,
    freeze_step: int = 960,
    read_lr: float = 3.0e-3,
    mask_lr: float = 0.10,
    warmup_steps: int = 20,
    seed: int = 42,
    eval_batch_size: int = 16,
    strict_fp32: bool = False,
    allow_hardening_drift: bool = False,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    s_dir = out_dir / f"sparse_{variant}"
    sum_path = s_dir / "summary.json"
    if (s_dir / "complete.json").is_file() and sum_path.is_file():
        print(f"[2c sparse:{variant}] Already complete, skipping.")
        return json.loads(sum_path.read_text(encoding="utf-8"))

    s_dir.mkdir(parents=True, exist_ok=True)
    l0_lambda = float(dense_summary["lambda_clean_headroom_scaled"])
    torch.manual_seed(seed)

    # Load model directly in FP32 and keep backbone FP32 throughout (TF32 matmul flag only unless --strict-fp32)
    if strict_fp32:
        pdc.set_strict_fp32()
    else:
        pdc.set_fp32_tf32()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.config.use_cache = False
    cache = hc.SharedMaskCache(seed=1000 + seed, group_size=4, device=device)
    mods = rm.install(model, rank=1, seed=seed, mask_init=1.0, gate=cache.gate)

    loop_res = _run_sparse_l0_loop(
        model, mods, cache, train_items, val_items, step_batches, device,
        variant=variant, l0_lambda=l0_lambda, total_steps=total_steps,
        freeze_step=freeze_step, read_lr=read_lr, mask_lr=mask_lr,
        warmup_steps=warmup_steps, strict_fp32=strict_fp32, s_dir=s_dir,
        model_dir=model_dir, batch_order_source=batch_order_source, seed=seed,
    )
    hardening_info = loop_res["hardening"]
    sec_per_step_first10 = loop_res["sec_per_step_first10"]
    total_train_sec = loop_res["total_train_sec"]

    # --- Strict FP32 Final Evaluation (backbone stayed FP32 throughout) ---
    pdc.set_strict_fp32()
    model.config.use_cache = True
    model.eval()
    rm.set_gate(model, None)

    ce_base = float(dense_summary["val128_base_ce"])
    ce_dense = float(dense_summary["val128_dense_ce"])
    ce_sparse, _ = _mean_ce(model, val_items, device)
    d_gain = ce_base - ce_dense
    s_gain = ce_base - ce_sparse
    ce_rec_pct = 100.0 * s_gain / d_gain if d_gain > 1e-9 else None

    survivors = []
    for m in mods:
        la = m.rewire_log_alpha.detach().float().cpu()
        z_det = hc.deterministic_gate(la)
        act = torch.nonzero(z_det > 0.0, as_tuple=False).flatten().tolist()
        if not act:
            continue
        dw = m.down_proj.weight.detach().float().cpu()
        for j in act:
            survivors.append({
                "layer": int(m.layer), "idx": int(j), "label": f"L{m.layer} #{j}",
                "log_alpha": round(float(la[j]), 4), "v_norm": round(float(dw[:, j].norm().item()), 4),
            })

    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None}
    special_ids.update({pdc.DEFAULT_IM_END_ID, pdc.DEFAULT_ENDOFTEXT_ID})
    tags_all = [s1._response_slice_and_tags(it, tokenizer, special_ids)[3] for it in val_items]
    with pdc.rewire_off(model):
        nll_base = s1.compute_per_token_nll(model, val_items, device)
    with pb.dense_lora_overlay(model, dense_summary["adapter_dir"]):
        nll_dense = s1.compute_per_token_nll(model, val_items, device)
    nll_sparse = s1.compute_per_token_nll(model, val_items, device)
    decomp = pdc.aggregate_token_gains(
        [{"g_dense": (nb - nd).tolist(), "g_sparse": (nb - ns).tolist(), "tags": tg}
         for nb, nd, ns, tg in zip(nll_base, nll_dense, nll_sparse, tags_all)],
        n_bootstrap=10_000, seed=42,
    )

    val_eval = pdc.eval_greedy_dual_fp32(
        model, val_items, tokenizer, batch_size=eval_batch_size,
        responses_jsonl_path=s_dir / "val128_responses.jsonl", strict_invariants=False,
    )
    c150_eval = (
        pdc.eval_greedy_dual_fp32(
            model, cohort150_items, tokenizer, batch_size=eval_batch_size,
            responses_jsonl_path=s_dir / "cohort150_responses.jsonl", strict_invariants=False,
        )
        if cohort150_items else None
    )

    rlens_stats = None
    if rlens_pt and Path(rlens_pt).is_file() and survivors:
        obj = torch.load(rlens_pt, map_location="cpu", weights_only=False)
        rlens_j = obj["J"]
        downs = {int(m.layer): m.down_proj.weight.detach().float().cpu() for m in mods}
        norm_w = model.model.norm.weight.detach().float().cpu()
        w_u = model.lm_head.weight.detach().float().cpu()
        id_to_str = [tokenizer.decode([i], skip_special_tokens=False) for i in range(w_u.shape[0])]
        rlens_stats = pdc.compute_rlens_18probe_stats(survivors, downs, norm_w, w_u, rlens_j, id_to_str)

    b1_shifts = None
    if shared_base_stream and Path(shared_base_stream).is_file() and survivors:
        s_items = pdc.load_items_or_sequences(shared_base_stream)
        b1_shifts = _compute_b1_activation_shifts_clean(model, survivors, s_items, tokenizer, special_ids, device)

    invariant_failures: list[str] = []
    if hardening_info and hardening_info["hardening_delta_ce"] >= 0.002 and not allow_hardening_drift:
        invariant_failures.append(f"hardening_delta_ce={hardening_info['hardening_delta_ce']} >= 0.002")
    nz_in_band = 4 <= len(survivors) <= 40
    if not nz_in_band:
        invariant_failures.append(f"nz={len(survivors)} outside target band [4, 40]")
    invariant_failures.extend(val_eval.get("invariant_failures", []))
    if c150_eval:
        invariant_failures.extend(c150_eval.get("invariant_failures", []))

    precision_label = "strict_fp32" if strict_fp32 else "fp32_tf32_train->strict_fp32_eval"
    summary = {
        "variant": variant,
        "env": pdc.runtime_env_info(precision_label),
        "batch_order_source": batch_order_source,
        "l0_lambda": l0_lambda,
        "read_lr": read_lr,
        "mask_lr": mask_lr,
        "total_steps": total_steps,
        "freeze_step": freeze_step,
        "sec_per_step_first10": sec_per_step_first10,
        "total_train_sec": total_train_sec,
        "n_survivors": len(survivors),
        "nz_in_target_band": nz_in_band,
        "survivors": survivors,
        "hardening": hardening_info,
        "invariant_failures": invariant_failures,
        "val128_base_ce": round(ce_base, 6),
        "val128_dense_ce": round(ce_dense, 6),
        "val128_sparse_ce": round(ce_sparse, 6),
        "val128_ce_recovery_pct": round(ce_rec_pct, 3) if ce_rec_pct is not None else None,
        "val128_greedy": {k: v for k, v in val_eval.items() if k != "per_item"},
        "cohort150_greedy": {k: v for k, v in c150_eval.items() if k != "per_item"} if c150_eval else None,
        "rlens_18probe": rlens_stats,
        "b1_activation_shifts": b1_shifts,
        "ce_decomposition": decomp,
    }
    pdc.write_json_atomic(s_dir / "val128_greedy.json", val_eval)
    if c150_eval:
        pdc.write_json_atomic(s_dir / "cohort150_greedy.json", c150_eval)
    pdc.write_json_atomic(sum_path, summary)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[2c sparse:{variant}] nz={len(survivors)} | CE rec={ce_rec_pct:.2f}% | val128 TM={100*val_eval['true_math_acc']:.2f}%")
    if hardening_info and hardening_info["hardening_delta_ce"] >= 0.002 and not allow_hardening_drift:
        raise AssertionError(f"Stage 2c hardening drift exceeded 0.002: {hardening_info}")
    pdc.write_json_atomic(s_dir / "complete.json", {"complete": True, "variant": variant, "n_survivors": len(survivors)})
    return summary


def main() -> int:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description="Phase D Stage 2: Clean-Gold Counterfactual")
    ap.add_argument("--model-dir", default=pb.DEFAULT_PATHS["model_dir"])
    ap.add_argument("--train-items", required=True)
    ap.add_argument("--val-items", default=pb.DEFAULT_PATHS["val128_gold_items"])
    ap.add_argument("--cohort150-items", default=None)
    ap.add_argument("--order-json", default=None)
    ap.add_argument("--rlens-pt", default=pb.DEFAULT_PATHS["rlens_pt"])
    ap.add_argument("--shared-base-stream", default=s1.DEFAULT_SHARED_BASE_STREAM)
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-d/stage2_clean_gold")
    ap.add_argument("--stages", default="gate,dense,sparse")
    ap.add_argument("--sparse-variant", choices=["plain", "nocalc", "both"], default="plain")
    ap.add_argument("--batch-size-eval", type=int, default=16)
    ap.add_argument("--sparse-steps", type=int, default=1024)
    ap.add_argument("--freeze-step", type=int, default=960)
    ap.add_argument("--strict-fp32", action="store_true", help="Disable TF32 during Stage 2c training")
    ap.add_argument("--skip-raw-repro-gate", action="store_true", help="Skip Stage 2b Raw-Gold 0.1777 ΔCE reproduction gate")
    ap.add_argument("--raw-repro-tol", type=float, default=0.002)
    ap.add_argument("--allow-hardening-drift", action="store_true")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}

    req_paths: dict[str, Any] = {
        "model_dir": args.model_dir,
        "train_items": args.train_items,
        "val_items": args.val_items,
    }
    if args.order_json:
        req_paths["order_json"] = args.order_json
    if args.cohort150_items:
        req_paths["cohort150_items"] = args.cohort150_items
    pdc.preflight_check(
        req_paths,
        require_peft=("dense" in stages or "sparse" in stages),
        allow_transformers_v5=args.allow_transformers_v5,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    raw_train = _load_list(args.train_items)
    raw_val = _load_list(args.val_items)
    cohort150 = _load_list(args.cohort150_items) if args.cohort150_items and Path(args.cohort150_items).is_file() else None
    epoch1_ids, batch_order_source = _load_epoch1_order(raw_train, args.order_json, base_seed=42)
    full_step_batches = _build_step_batches(
        raw_train, epoch1_ids, steps=max(args.sparse_steps, 64), examples_per_step=8, base_seed=42
    )
    dense_batches = full_step_batches[:64]
    sparse_batches = full_step_batches[: args.sparse_steps]

    gate_sum = _run_stage_2a_gate(args.model_dir, raw_train, raw_val, tokenizer, out_dir, device) if "gate" in stages else (
        json.loads((out_dir / "data_gate.json").read_text(encoding="utf-8"))
    )
    best_tmpl = gate_sum["selected_plain_closing"]

    clean_train = {
        "nocalc": pdc.build_clean_gold_items(raw_train, tokenizer, mode="nocalc"),
        "plain": pdc.build_clean_gold_items(raw_train, tokenizer, mode="plain", closing_template=best_tmpl),
    }
    clean_val = {
        "nocalc": pdc.build_clean_gold_items(raw_val, tokenizer, mode="nocalc"),
        "plain": pdc.build_clean_gold_items(raw_val, tokenizer, mode="plain", closing_template=best_tmpl),
    }

    dense_sums: dict[str, dict[str, Any]] = {}
    if "dense" in stages:
        if not args.skip_raw_repro_gate:
            repro = _train_dense_lora_variant(
                "raw_repro", args.model_dir, raw_train, raw_val, None,
                dense_batches, tokenizer, out_dir, device,
                batch_order_source=batch_order_source, eval_batch_size=args.batch_size_eval,
                skip_greedy_eval=True,
            )
            diff = abs(float(repro["val128_delta_ce"]) - REF_GOLD_DELTA_CE)
            if diff > args.raw_repro_tol:
                raise AssertionError(
                    f"Stage 2b Raw-Gold reproduction gate FAILED: "
                    f"got ΔCE={repro['val128_delta_ce']:.6f} vs ref={REF_GOLD_DELTA_CE:.6f} "
                    f"(diff={diff:.6f} > tol={args.raw_repro_tol})"
                )
            print(f"[2b raw_repro gate] PASSED (ΔCE={repro['val128_delta_ce']:.6f}, diff={diff:.6f})")
        for var in ("nocalc", "plain"):
            dense_sums[var] = _train_dense_lora_variant(
                var, args.model_dir, clean_train[var], clean_val[var], cohort150,
                dense_batches, tokenizer, out_dir, device,
                batch_order_source=batch_order_source, eval_batch_size=args.batch_size_eval,
            )
    else:
        for var in ("nocalc", "plain"):
            sp_sum = out_dir / f"dense_{var}" / "summary.json"
            if sp_sum.is_file():
                dense_sums[var] = json.loads(sp_sum.read_text(encoding="utf-8"))

    if "sparse" in stages:
        variants = ("nocalc", "plain") if args.sparse_variant == "both" else (args.sparse_variant,)
        for var in variants:
            if var not in dense_sums:
                raise FileNotFoundError(f"Stage 2c requires dense summary for '{var}' in {out_dir / f'dense_{var}'}")
            _train_sparse_clean_variant(
                var, args.model_dir, clean_train[var], clean_val[var], cohort150,
                dense_sums[var], sparse_batches, tokenizer, out_dir, device,
                batch_order_source=batch_order_source,
                rlens_pt=args.rlens_pt, shared_base_stream=args.shared_base_stream,
                total_steps=args.sparse_steps, freeze_step=args.freeze_step,
                eval_batch_size=args.batch_size_eval, strict_fp32=args.strict_fp32,
                allow_hardening_drift=args.allow_hardening_drift,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
