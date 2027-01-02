#!/usr/bin/env python3
"""Phase E Full Analysis Suite (Stages 2D & 3D):
  1. ``ce_decomp``: Per-token additive CE decomposition on val473 (3 coarse + 6 fine +
     post_equals_digit + 1st-vs-2nd <<, 10,000-resample problem-level bootstrap CIs).
  2. ``behavior``: Zero-GPU CPU Experiments A, B, and C on test-1319 (delegates directly to
     ``scripts/analyze_test1319_behavior.py`` against pinned GSM8K parquet + adds Arm A sparse_s42/s43
     fidelity + MATH-500 OOD summary & MWU tests).
  3. ``lenses``: Official Neuronpedia J-Lens & R-Lens decoding (orientation sanity check, 18 probes,
     1,000-draw real-neuron null, exact O(S,R) & C(R<-S) coverage in Raw / J-Lens / R-Lens spaces,
     and top-5 write-space SVD + top-token readouts for best vs worst Random LNM draws).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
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


# ==============================================================================
# 1. Per-Token CE Decomposition on val473
# ==============================================================================

def _per_token_nll_list(model, items: Sequence[Mapping[str, Any]], *, pad_token_id: int) -> list[np.ndarray]:
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    model.eval()
    out_arrays: list[np.ndarray] = []
    with torch.inference_mode():
        for it in items:
            ids = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([it["labels"]], dtype=torch.long, device=device)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            shift_lbl = lbl[:, 1:]
            valid = shift_lbl[0] != -100
            v_logits = logits[0][valid]
            v_lbl = shift_lbl[0][valid]
            nll = F.cross_entropy(v_logits, v_lbl, reduction="none").cpu().numpy().astype(np.float64)
            out_arrays.append(nll)
    return out_arrays


def _discover_regime_seed_dirs(
    parent_dir: Path,
    prefix: str,
    *,
    required_rel_file: str | None = None,
    base_seeds: Sequence[int] = (42, 43),
) -> list[tuple[int, Path]]:
    """Discover ``(seed, path)`` entries matching ``^{prefix}(\\d+)$`` sorted by integer seed."""
    seeds: set[int] = {int(s) for s in base_seeds}
    if parent_dir.is_dir():
        pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
        for sub in parent_dir.iterdir():
            if not sub.is_dir():
                continue
            m = pat.match(sub.name)
            if m:
                seeds.add(int(m.group(1)))
    out: list[tuple[int, Path]] = []
    for s in sorted(seeds):
        p = parent_dir / f"{prefix}{s}"
        if required_rel_file is None or (p / required_rel_file).exists():
            out.append((s, p))
    return out


def _restore_regime_artifacts_from_mirror(
    *,
    regime: str,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    need_dense: bool = False,
    need_val: bool = False,
    need_sparse: bool = False,
    need_eval_base: bool = False,
) -> Path:
    """Auto-restore missing local NVMe inputs from persistent ``mirror_root`` (fresh-pod safe; Fix #5)."""
    resolved_data_dir = pec.resolve_regime_data_dir(regime, data_dir, work_root)
    if mirror_root is None:
        return resolved_data_dir

    rdir = work_root / regime
    mrdir = mirror_root / regime
    if need_val:
        resolved_data_dir = pec.ensure_regime_data_files_from_mirror(
            regime, data_dir, work_root, mirror_root, splits=("val",)
        )
    else:
        resolved_data_dir = pec.resolve_regime_data_dir(regime, data_dir, work_root)

    if need_dense:
        pec.ensure_unit_present_from_mirror(
            rdir / f"dense_{regime}",
            mrdir / f"dense_{regime}",
            required_rel_files=("adapter/adapter_model.safetensors",),
        )

    if need_sparse:
        sparse_prefix = f"sparse_{regime}_s"
        sp_seeds: set[int] = {42, 43}
        if mrdir.is_dir():
            sp_pat = re.compile(rf"^{re.escape(sparse_prefix)}(\d+)$")
            for sub in mrdir.iterdir():
                if sub.is_dir():
                    m = sp_pat.match(sub.name)
                    if m:
                        sp_seeds.add(int(m.group(1)))
        for s in sorted(sp_seeds):
            pec.ensure_unit_present_from_mirror(
                rdir / f"{sparse_prefix}{s}",
                mrdir / f"{sparse_prefix}{s}",
                required_rel_files=("survivors.json",),
            )
        m_ctrl = mrdir / "controls"
        if m_ctrl.is_dir():
            for sub in sorted(m_ctrl.iterdir()):
                if sub.is_dir():
                    pec.ensure_unit_present_from_mirror(rdir / "controls" / sub.name, sub)

    if need_eval_base:
        pec.ensure_file_present_from_mirror(data_dir / "gsm8k_test1319.jsonl", mirror_root / "data" / "gsm8k_test1319.jsonl")
        pec.ensure_file_present_from_mirror(data_dir / "math500_test.jsonl", mirror_root / "data" / "math500_test.jsonl")
        for src_reg in (regime, "gold", "scout"):
            for bench_dir in ("eval_test1319", "eval_math500"):
                pec.ensure_unit_present_from_mirror(
                    work_root / src_reg / bench_dir / "base",
                    mirror_root / src_reg / bench_dir / "base",
                    required_rel_files=("responses.jsonl",),
                )

    return resolved_data_dir


def run_val_ce_decomposition(
    *,
    regime: str,
    model_dir: Path,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_data_dir = _restore_regime_artifacts_from_mirror(
        regime=regime,
        data_dir=data_dir,
        work_root=work_root,
        mirror_root=mirror_root,
        need_dense=True,
        need_val=True,
        need_sparse=True,
    )
    val_items = pdc.load_items_or_sequences(resolved_data_dir / f"{regime}_val.jsonl")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    # Precompute Llama-3.1 token tags (legacy 3+6 AND Wave 0 extended 9-role) for every val item
    tags_per_item: list[list[dict[str, Any]]] = []
    ext_cats_per_item: list[list[str]] = []
    for it in val_items:
        p_len = int(it["prompt_tokens"])
        resp_ids = [int(x) for x in it["input_ids"][p_len:]]
        resp_strs = [tok.decode([tid], skip_special_tokens=False) for tid in resp_ids]
        tags_per_item.append(
            pdc.classify_response_tokens(resp_ids, resp_strs, special_ids=pec.LLAMA3_SPECIAL_IDS)
        )
        ext_cats_per_item.append(
            pec.classify_extended_response_tokens(
                resp_ids,
                resp_strs,
                gold_str=it.get("gold"),
                special_ids=pec.LLAMA3_SPECIAL_IDS,
            )
        )

    print(f"[ce_decomp:{regime}] Computing Base & Dense per-token FP32 NLL on {len(val_items)} val items ...", flush=True)
    pec.ensure_base_model_present(model_dir)
    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    base_nlls = _per_token_nll_list(base, val_items, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID)

    dense_dir = work_root / regime / f"dense_{regime}" / "adapter"
    peft_dense = PeftModel.from_pretrained(base, str(dense_dir))
    dense_nlls = _per_token_nll_list(peft_dense, val_items, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID)
    del peft_dense, base
    gc.collect()
    torch.cuda.empty_cache()

    # Always compute & log Dense-only extended profile (works with zero sparse checkpoints!)
    dense_ext_problems = [
        {"g_dense": (bn - dn).tolist(), "ext_cats": ec}
        for bn, dn, ec in zip(base_nlls, dense_nlls, ext_cats_per_item)
    ]
    dense_profile = pec.compute_extended_token_profile(dense_ext_problems)
    pc = dense_profile["pos_neg_cancellation"]
    conc = dense_profile["concentration"]
    f16 = dense_profile["position_bins"]["final_16_tokens"]
    print(
        f"  [ce_decomp:{regime}] DENSE PROFILE | ΔCE_net={pc['delta_net']:.4f} "
        f"(+={pc['delta_pos']:.4f}, -={pc['delta_neg']:.4f}, cancel={pc['cancel_ratio']}) | "
        f"PR_tok={conc['pr_token']:.1f} (f_tok={conc['f_tok']:.4f}, top5%={100*conc['top_5pct_share']:.1f}%) | "
        f"final16_mean_d={f16['mean_d']:.4f}",
        flush=True,
    )

    rdir = work_root / regime
    targets: list[tuple[str, Path]] = []
    for s, d in _discover_regime_seed_dirs(rdir, f"sparse_{regime}_s", required_rel_file="rewire_state.safetensors"):
        targets.append((f"{regime}_sparse_s{s}", d / "rewire_state.safetensors"))
    for s, d in _discover_regime_seed_dirs(rdir / "controls", f"{regime}_reset_l0_s", required_rel_file="rewire_state.safetensors"):
        targets.append((f"{regime}_reset_l0_s{s}", d / "rewire_state.safetensors"))
    for m in range(8):
        p = rdir / "controls" / f"{regime}_layer_norm_matched_m{m}" / "rewire_state.safetensors"
        if p.exists():
            targets.append((f"{regime}_layer_norm_matched_m{m}", p))

    results: dict[str, Any] = {}
    if targets:
        # Load fresh base + FastRewireMLP once for all sparse/control models
        base = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda")
        pec.install_fast_rewire(base, rank=1, seed=42)
        pec.set_fast_rewire_gate(base, None)

        for name, state_path in targets:
            pec.load_fast_rewire_state(base, state_path)
            sp_nlls = _per_token_nll_list(base, val_items, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID)
            problems = []
            ext_problems = []
            for bn, dn, sn, tags, ec in zip(base_nlls, dense_nlls, sp_nlls, tags_per_item, ext_cats_per_item):
                gd = (bn - dn).tolist()
                gs = (bn - sn).tolist()
                problems.append({"g_dense": gd, "g_sparse": gs, "tags": tags})
                ext_problems.append({"g_dense": gd, "g_sparse": gs, "ext_cats": ec})
            agg = pdc.aggregate_token_gains(problems, min_dense_contrib=0.005, n_bootstrap=n_bootstrap, seed=42)
            agg["extended"] = pec.compute_extended_token_profile(ext_problems)
            results[name] = agg
            print(
                f"  [ce_decomp] {name:28s} | ΔCE_d={agg['coarse']['delta_total_dense']:.4f} "
                f"| ΔCE_s={agg['coarse']['delta_total_sparse']:.4f} | rec={100*(agg['coarse']['overall_recovery'] or 0):.2f}%",
                flush=True,
            )

        del base
        gc.collect()
        torch.cuda.empty_cache()

    out_dir = rdir / "analysis"
    out_path = out_dir / "ce_decomp_val473.json"
    summary = {"regime": regime, "n_val": len(val_items), "dense_profile": dense_profile, "models": results}
    pdc.write_json_atomic(out_path, summary)
    if mirror_root:
        pec.mirror_file_bytes(out_path, mirror_root / regime / "analysis" / "ce_decomp_val473.json")
    return summary


# ==============================================================================
# 1b. Dense-to-Sparse Forward-KL Common Functional Ruler (Wave 0)
# ==============================================================================

def _compute_item_kl_single_adapter_swap(
    peft_model,
    items: Sequence[Mapping[str, Any]],
    sparse_adapter_names: Sequence[str],
    device: Any,
) -> dict[str, Any]:
    """Compute exact FP32 token-weighted forward KL sums ``KL(pi_D || pi_0)`` and
    ``KL(pi_D || pi_S)`` per item on a single ``PeftModel`` with multiple loaded LoRA adapters.
    Restores ``requires_grad_(False)`` on all parameters after ``disable_adapter()`` / ``set_adapter()``
    (per ``docs/agents/experiment-lessons.md``).
    """
    import torch
    import torch.nn.functional as F

    def _refreeze():
        for p in peft_model.parameters():
            if p.requires_grad:
                p.requires_grad_(False)

    peft_model.eval()
    _refreeze()
    kl_d0: list[float] = []
    kl_ds: dict[str, list[float]] = {name: [] for name in sparse_adapter_names}
    tok_counts: list[int] = []

    with torch.inference_mode():
        for it in items:
            ids = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([it["labels"]], dtype=torch.long, device=device)
            shift_lbl = lbl[:, 1:]
            valid = shift_lbl[0] != -100
            n_v = int(valid.sum().item())
            if n_v <= 0:
                continue

            peft_model.set_adapter("dense")
            _refreeze()
            logits_d = peft_model(input_ids=ids, use_cache=False).logits[0, :-1, :][valid].float()
            log_p_d = F.log_softmax(logits_d, dim=-1)
            p_d = log_p_d.exp()

            with peft_model.disable_adapter():
                logits_0 = peft_model(input_ids=ids, use_cache=False).logits[0, :-1, :][valid].float()
                log_p_0 = F.log_softmax(logits_0, dim=-1)
                val_d0 = float((p_d * (log_p_d - log_p_0)).sum().item())
            _refreeze()

            kl_d0.append(max(0.0, val_d0))
            tok_counts.append(n_v)

            for sname in sparse_adapter_names:
                peft_model.set_adapter(sname)
                _refreeze()
                logits_s = peft_model(input_ids=ids, use_cache=False).logits[0, :-1, :][valid].float()
                log_p_s = F.log_softmax(logits_s, dim=-1)
                val_ds = float((p_d * (log_p_d - log_p_s)).sum().item())
                kl_ds[sname].append(max(0.0, val_ds))

    _refreeze()
    return {
        "kl_d_vs_base": kl_d0,
        "kl_d_vs_sparse": kl_ds,
        "tok_counts": tok_counts,
    }


ROLLOUT_JOIN_VERSION = "v2_respect_capped"


def _build_rollout_sequence(
    prefix: Sequence[int],
    text: str,
    tokenizer: Any,
    *,
    is_capped: bool,
    max_seq_len: int,
) -> tuple[list[int], list[int], dict[str, Any]] | None:
    """Build single-BOS rollout sequence respecting termination (never appends EOT on capped rollouts)."""
    comp = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    if not is_capped and (not comp or comp[-1] != pec.LLAMA3_EOT_ID):
        comp.append(pec.LLAMA3_EOT_ID)
    raw_full = list(prefix) + comp
    truncated = len(raw_full) > int(max_seq_len)
    ids = raw_full[: int(max_seq_len)]
    if len(ids) <= len(prefix):
        return None
    labels = [-100] * len(prefix) + ids[len(prefix) :]
    terminated_naturally = bool((not is_capped) and (ids[-1] == pec.LLAMA3_EOT_ID))
    meta = {
        "capped": bool(is_capped),
        "truncated_to_max_seq_len": bool(truncated),
        "terminated_naturally": terminated_naturally,
        "rollout_join_version": ROLLOUT_JOIN_VERSION,
    }
    return ids, labels, meta


def _is_response_capped(rec: Mapping[str, Any]) -> bool:
    return bool(rec.get("capped", False)) or (str(rec.get("finish_reason", "")).lower() == "length")


def _load_prefix_bank_from_responses(
    responses_path: Path,
    tokenizer: Any,
    *,
    max_items: int = 200,
    max_seq_len: int = 2048,
) -> list[dict[str, Any]]:
    rows = pdc.load_items_or_sequences(responses_path)
    rows.sort(key=lambda r: str(r.get("id", "")))
    out: list[dict[str, Any]] = []
    for r in rows[: int(max_items)]:
        text = str(r.get("text", "") or "")
        if not text:
            continue
        # Resolve exact prompt_ids from saved file or source question
        pids = r.get("prompt_ids")
        if pids:
            prefix = [int(x) for x in pids]
        else:
            q_text = r.get("question") or r.get("problem")
            if not q_text:
                continue
            tmpl = pec.MATH500_USER_TEMPLATE.format(problem=q_text) if "problem" in r else pec.GSM8K_USER_TEMPLATE.format(question=q_text)
            p_str = pec.render_llama3_prompt(tokenizer, tmpl)
            prefix = pec.encode_llama3_prompt_ids(tokenizer, p_str)
        built = _build_rollout_sequence(
            prefix, text, tokenizer, is_capped=_is_response_capped(r), max_seq_len=max_seq_len
        )
        if built is None:
            continue
        ids, labels, term_meta = built
        is_math500 = ("answer" in r) and ("gold" not in r)
        rec_out: dict[str, Any] = {
            "id": str(r.get("id", len(out))),
            "input_ids": ids,
            "labels": labels,
            "prompt_tokens": len(prefix),
            "answer_format": "math500_boxed" if is_math500 else "gsm8k_numeric",
            **term_meta,
        }
        gold_val = r.get("gold") if r.get("gold") is not None else r.get("answer")
        if gold_val is not None:
            rec_out["gold"] = str(gold_val)
        out.append(rec_out)
    return out


def _join_responses_with_prompts(responses_path: Path, prompts_jsonl: Path, tokenizer: Any, *, max_items: int = 200, max_seq_len: int = 2048) -> list[dict[str, Any]]:
    if not responses_path.exists() or not prompts_jsonl.exists():
        return []
    prompt_map = {str(r["id"]): r for r in pdc.load_items_or_sequences(prompts_jsonl)}
    rows = pdc.load_items_or_sequences(responses_path)
    rows.sort(key=lambda r: str(r.get("id", "")))
    out: list[dict[str, Any]] = []
    for r in rows[: int(max_items)]:
        qid = str(r.get("id", ""))
        src = prompt_map.get(qid)
        text = str(r.get("text", "") or "")
        if not src or not text:
            continue
        if src.get("prompt_ids"):
            prefix = [int(x) for x in src["prompt_ids"]]
        else:
            prefix = pec.encode_llama3_prompt_ids(tokenizer, str(src["prompt"]))
        built = _build_rollout_sequence(
            prefix, text, tokenizer, is_capped=_is_response_capped(r), max_seq_len=max_seq_len
        )
        if built is None:
            continue
        ids, labels, term_meta = built
        has_gold = (r.get("gold") is not None) or (src.get("gold") is not None)
        has_answer = (r.get("answer") is not None) or (src.get("answer") is not None)
        is_math500 = has_answer and not has_gold
        gold_val = (
            r.get("gold")
            if r.get("gold") is not None
            else (src.get("gold") if src.get("gold") is not None else (r.get("answer") if r.get("answer") is not None else src.get("answer")))
        )
        rec_out: dict[str, Any] = {
            "id": qid,
            "input_ids": ids,
            "labels": labels,
            "prompt_tokens": len(prefix),
            "answer_format": "math500_boxed" if is_math500 else "gsm8k_numeric",
            **term_meta,
        }
        if gold_val is not None:
            rec_out["gold"] = str(gold_val)
        out.append(rec_out)
    return out


def run_dense_forward_kl(
    *,
    regime: str,
    model_dir: Path,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    kl_max_items: int = 200,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    resolved_data_dir = _restore_regime_artifacts_from_mirror(
        regime=regime,
        data_dir=data_dir,
        work_root=work_root,
        mirror_root=mirror_root,
        need_dense=True,
        need_val=True,
        need_sparse=True,
        need_eval_base=True,
    )
    rdir = work_root / regime
    dense_dir = rdir / f"dense_{regime}" / "adapter"
    if not (dense_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Dense adapter missing for dense_kl: {dense_dir}")

    sparse_adapters: list[tuple[str, Path]] = []
    for s, d in _discover_regime_seed_dirs(rdir, f"sparse_{regime}_s", required_rel_file="lora_export/adapter_model.safetensors"):
        sparse_adapters.append((f"{regime}_sparse_s{s}", d / "lora_export"))
    for s, d in _discover_regime_seed_dirs(rdir / "controls", f"{regime}_reset_l0_s", required_rel_file="lora_export/adapter_model.safetensors"):
        sparse_adapters.append((f"{regime}_reset_l0_s{s}", d / "lora_export"))
    for m in range(8):
        lp = rdir / "controls" / f"{regime}_layer_norm_matched_m{m}" / "lora_export"
        if (lp / "adapter_model.safetensors").exists():
            sparse_adapters.append((f"{regime}_layer_norm_matched_m{m}", lp))

    if not sparse_adapters:
        raise FileNotFoundError(
            f"[dense_kl:{regime}] No sparse/control lora_export adapters found under {rdir} "
            f"(checked mirror={mirror_root}). Restore sparse checkpoints before running dense_kl."
        )

    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pec.ensure_base_model_present(model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    banks: dict[str, list[dict[str, Any]]] = {}
    val_items = pdc.load_items_or_sequences(resolved_data_dir / f"{regime}_val.jsonl")
    val_items.sort(key=lambda r: str(r.get("id", "")))
    banks["regime_val"] = val_items[: int(kl_max_items)]

    # GSM8K base rollout bank (fall back to gold / scout if regime dir lacks base responses)
    gsm_resp = next(
        (
            p
            for p in (
                rdir / "eval_test1319" / "base" / "responses.jsonl",
                work_root / "gold" / "eval_test1319" / "base" / "responses.jsonl",
                work_root / "scout" / "eval_test1319" / "base" / "responses.jsonl",
            )
            if p.exists()
        ),
        None,
    )
    if gsm_resp is not None and (data_dir / "gsm8k_test1319.jsonl").exists():
        b_gsm = _join_responses_with_prompts(gsm_resp, data_dir / "gsm8k_test1319.jsonl", tok, max_items=kl_max_items)
        if b_gsm:
            banks["gsm8k_base_rollout"] = b_gsm

    m500_resp = next(
        (
            p
            for p in (
                rdir / "eval_math500" / "base" / "responses.jsonl",
                work_root / "gold" / "eval_math500" / "base" / "responses.jsonl",
                work_root / "scout" / "eval_math500" / "base" / "responses.jsonl",
            )
            if p.exists()
        ),
        None,
    )
    if m500_resp is not None and (data_dir / "math500_test.jsonl").exists():
        b_m500 = _join_responses_with_prompts(m500_resp, data_dir / "math500_test.jsonl", tok, max_items=kl_max_items)
        if b_m500:
            banks["math500_base_rollout"] = b_m500

    print(
        f"[dense_kl:{regime}] Loading Base + Dense + {len(sparse_adapters)} adapters across banks={list(banks.keys())} ...",
        flush=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    peft_m = PeftModel.from_pretrained(base, str(dense_dir), adapter_name="dense", is_trainable=False)
    for sname, spath in sparse_adapters:
        peft_m.load_adapter(str(spath), adapter_name=sname, is_trainable=False)
    snames = [sn for sn, _ in sparse_adapters]

    bank_out: dict[str, Any] = {}
    for bname, b_items in banks.items():
        raw = _compute_item_kl_single_adapter_swap(peft_m, b_items, snames, device=next(peft_m.parameters()).device)
        bank_models: dict[str, Any] = {}
        for sname in snames:
            stats = pec.compute_prefix_kl_recovery(
                raw["kl_d_vs_base"],
                raw["kl_d_vs_sparse"][sname],
                raw["tok_counts"],
                n_bootstrap=n_bootstrap,
                seed=42,
            )
            bank_models[sname] = stats
            print(
                f"  [dense_kl:{regime}/{bname}] {sname:28s} | "
                f"KL(D||0)={stats['kl_dense_vs_base']:.5f} | KL(D||S)={stats['kl_dense_vs_sparse']:.5f} | "
                f"R_KL={100.0*(stats['kl_recovery'] or 0):.2f}%",
                flush=True,
            )
        bank_out[bname] = {"n_items": len(raw["tok_counts"]), "models": bank_models}

    del peft_m, base
    gc.collect()
    torch.cuda.empty_cache()

    out = {"regime": regime, "kl_max_items": int(kl_max_items), "banks": bank_out}
    out_path = rdir / "analysis" / "dense_forward_kl.json"
    pdc.write_json_atomic(out_path, out)
    if mirror_root:
        pec.mirror_file_bytes(out_path, mirror_root / regime / "analysis" / "dense_forward_kl.json")
    return out


# ==============================================================================
# 2. CPU Experiments A, B, and C + MATH-500 OOD Summary
# ==============================================================================

def _load_math500_models_summary(eval_math_dir: Path) -> dict[str, Any]:
    """Load MATH-500 per-model summaries directly from model subdirectories.

    Prefers sealed subdirs (``complete.json`` + ``summary.json``) when any exist; falls back to
    any subdir with ``summary.json`` for legacy/synthetic fixtures; falls back to
    ``math500_summary.json`` only when no model subdirectories exist.
    """
    if eval_math_dir.is_dir():
        sealed: dict[str, Any] = {}
        unsealed: dict[str, Any] = {}
        for sub in sorted(eval_math_dir.iterdir()):
            if not sub.is_dir():
                continue
            sp = sub / "summary.json"
            if not sp.is_file():
                continue
            rec = json.loads(sp.read_text(encoding="utf-8"))
            if (sub / "complete.json").is_file():
                sealed[sub.name] = rec
            else:
                unsealed[sub.name] = rec
        if sealed:
            return {k: sealed[k] for k in sorted(sealed.keys())}
        if unsealed:
            return {k: unsealed[k] for k in sorted(unsealed.keys())}

    math_sum_path = eval_math_dir / "math500_summary.json"
    if math_sum_path.is_file():
        ms = json.loads(math_sum_path.read_text(encoding="utf-8")).get("models", {})
        return {k: ms[k] for k in sorted(ms.keys())}
    return {}


def _assert_control_arm_parity(
    regime: str,
    gsm_models: Sequence[str],
    math_models: Sequence[str],
) -> dict[str, Any]:
    """Fail loudly if GSM8K and MATH-500 analyze different Reset-L0 or Random LNM control sets."""
    reset_prefix = f"{regime}_reset_l0_"
    lnm_prefix = f"{regime}_layer_norm_matched_m"
    gsm_reset = sorted(m for m in gsm_models if m.startswith(reset_prefix))
    math_reset = sorted(m for m in math_models if m.startswith(reset_prefix))
    gsm_lnm = sorted(m for m in gsm_models if m.startswith(lnm_prefix))
    math_lnm = sorted(m for m in math_models if m.startswith(lnm_prefix))
    if gsm_reset != math_reset or gsm_lnm != math_lnm:
        raise RuntimeError(
            f"Control-arm parity mismatch for regime '{regime}' between GSM8K and MATH-500: "
            f"GSM8K reset={gsm_reset} vs MATH-500 reset={math_reset}; "
            f"GSM8K lnm={gsm_lnm} vs MATH-500 lnm={math_lnm}"
        )
    return {
        "control_arm_parity_ok": True,
        "n_reset_l0": len(gsm_reset),
        "n_random_lnm": len(gsm_lnm),
    }


def run_behavioral_abc(
    *,
    regime: str,
    work_root: Path,
    mirror_root: Path | None,
    gsm8k_test_parquet: Path,
) -> dict[str, Any]:
    rdir = work_root / regime
    eval_dir = rdir / "eval_test1319"
    if mirror_root is not None:
        for bench_dir in ("eval_test1319", "eval_math500"):
            m_bench = mirror_root / regime / bench_dir
            if m_bench.is_dir():
                for sub in sorted(m_bench.iterdir()):
                    if sub.is_dir():
                        pec.ensure_unit_present_from_mirror(rdir / bench_dir / sub.name, sub)
                for fname in ("test1319_summary.json", "math500_summary.json"):
                    pec.ensure_file_present_from_mirror(rdir / bench_dir / fname, m_bench / fname)
    out_dir = rdir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "behavioral_analysis_test1319.json"

    cmd = [
        sys.executable,
        str(REPO / "scripts" / "analyze_test1319_behavior.py"),
        "--test1319-dir",
        str(eval_dir),
        "--gsm8k-parquet",
        str(gsm8k_test_parquet),
        "--out-json",
        str(out_json),
    ]
    print(f"[behavior:{regime}] Running CPU Exp A/B/C: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    # Augment Exp C with Arm A (joint sparse_s42/s43) fidelity + MATH-500 MWU summary
    beh = json.loads(out_json.read_text(encoding="utf-8"))
    from scripts import analyze_test1319_behavior as ab

    base_recs = ab.load_model_records(eval_dir / "base")
    dense_dir = eval_dir / f"dense_{regime}"
    if dense_dir.exists():
        dense_recs = ab.load_model_records(dense_dir)
        qids = sorted(base_recs.keys(), key=lambda s: int(s.split(":")[-1]))
        arm_a_fid = {}
        for s, sp_dir in _discover_regime_seed_dirs(eval_dir, f"{regime}_sparse_s", required_rel_file="responses.jsonl"):
            sn = f"{regime}_sparse_s{s}"
            arm_a_fid[sn] = ab.compute_exp_c_fidelity(qids, base_recs, dense_recs, ab.load_model_records(sp_dir))
        beh.setdefault("exp_c_fidelity", {}).setdefault(regime, {})["arm_a_sparse_per_model"] = arm_a_fid

    # Summarize MATH-500 OOD directly from per-model dirs & enforce control-arm parity with GSM8K
    ms = _load_math500_models_summary(rdir / "eval_math500")
    if ms:
        math_model_names = sorted(ms.keys())
        parity = _assert_control_arm_parity(regime, beh.get("models_analyzed", []), math_model_names)
        r_accs = [ms[k]["acc"] for k in math_model_names if k.startswith(f"{regime}_reset_l0_")]
        l_accs = [ms[k]["acc"] for k in math_model_names if k.startswith(f"{regime}_layer_norm_matched_m")]
        mwu = {}
        if r_accs and l_accs:
            mwu = {
                "reset_l0_mean": round(float(np.mean(r_accs)), 6),
                "lnm_mean": round(float(np.mean(l_accs)), 6),
                "mwu_two_sided": pdc.exact_mann_whitney_u_pvalue(r_accs, l_accs, alternative="two-sided"),
            }
        beh["math500_ood"] = {
            "models": ms,
            "models_analyzed": math_model_names,
            "control_arm_parity_ok": parity["control_arm_parity_ok"],
            "reset_l0_vs_lnm": mwu,
        }

    pdc.write_json_atomic(out_json, beh)
    if mirror_root:
        pec.mirror_file_bytes(out_json, mirror_root / regime / "analysis" / "behavioral_analysis_test1319.json")
    return beh


# ==============================================================================
# 3. Neuronpedia J/R-Lens Decoding, 1,000-Draw Null, O(S,R), C(R<-S) & Write SVD
# ==============================================================================

def _decode_top_tokens(vec_d: np.ndarray, norm_w: np.ndarray, w_u: np.ndarray, tok: Any, top_k: int = 10) -> list[str]:
    logits = (vec_d * norm_w) @ w_u.T
    top_ids = np.argsort(logits)[-top_k:][::-1]
    return [tok.decode([int(i)], skip_special_tokens=False) for i in top_ids]


def run_lens_and_subspace_audit(
    *,
    regime: str,
    model_dir: Path,
    lens_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    n_null_draws: int = 1000,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    jlens_path = lens_dir / pec.LLAMA31_JLENS_FILE
    rlens_path = lens_dir / pec.LLAMA31_RLENS_FILE
    if not jlens_path.exists() or not rlens_path.exists():
        from huggingface_hub import hf_hub_download

        lens_dir.mkdir(parents=True, exist_ok=True)
        tok_hf = pec.resolve_hf_token()
        for rel in (pec.LLAMA31_JLENS_FILE, pec.LLAMA31_RLENS_FILE):
            lp = lens_dir / rel
            if not lp.exists():
                print(f"[lenses] Auto-downloading missing {rel} from {pec.NEURONPEDIA_LENS_REPO} ...", flush=True)
                hf_hub_download(
                    repo_id=pec.NEURONPEDIA_LENS_REPO,
                    repo_type="model",
                    filename=rel,
                    local_dir=str(lens_dir),
                    cache_dir="/root/.hf_cache",
                    token=tok_hf,
                )
    jlens = pec.load_neuronpedia_lens_pt(jlens_path)
    rlens = pec.load_neuronpedia_lens_pt(rlens_path)

    pec.ensure_base_model_present(model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    id_to_str = [tok.decode([i], skip_special_tokens=False) for i in range(len(tok))]

    # Load base model on CPU once for both orientation check (Layer 31 directional derivative; P2-1)
    # and down_proj / norm / lm_head extraction
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True)
    j_orient = pec.verify_lens_orientation_with_model(jlens, model, check_layer=30, min_cos=0.5)
    r_orient = pec.verify_lens_orientation_with_model(rlens, model, check_layer=30, min_cos=0.5)
    print(
        f"[lenses] Orientation check (SPEC cos>0.5, normal>transposed): "
        f"J-Lens=({j_orient['cos_normal']:.4f} vs T={j_orient['cos_transposed']:.4f}), "
        f"R-Lens=({r_orient['cos_normal']:.4f} vs T={r_orient['cos_transposed']:.4f})",
        flush=True,
    )
    if not (j_orient["passed"] and r_orient["passed"]):
        raise AssertionError(f"Lens orientation check failed: J={j_orient}, R={r_orient}")

    down_by_layer = {
        idx: layer.mlp.down_proj.weight.detach().float().cpu()
        for idx, layer in enumerate(model.model.layers)
    }
    norm_w = model.model.norm.weight.detach().float().cpu()
    w_u = model.lm_head.weight.detach().float().cpu()
    del model

    # P2-4 fix: preconvert float64 numpy arrays ONCE before the 1,000-draw null (~2s instead of ~3 hrs!)
    downs_f64 = {L: pdc._to_numpy_f64(w) for L, w in down_by_layer.items()}
    jlens_f64 = {L: pdc._to_numpy_f64(j) for L, j in jlens.items()}
    rlens_f64 = {L: pdc._to_numpy_f64(j) for L, j in rlens.items()}

    _restore_regime_artifacts_from_mirror(
        regime=regime,
        data_dir=work_root / "data",
        work_root=work_root,
        mirror_root=mirror_root,
        need_sparse=True,
    )
    rdir = work_root / regime
    s42 = json.loads((rdir / f"sparse_{regime}_s42" / "survivors.json").read_text(encoding="utf-8"))
    s43 = json.loads((rdir / f"sparse_{regime}_s43" / "survivors.json").read_text(encoding="utf-8"))

    # 1. 18-probe decoding for s42, s43, any extra discovered sparse seeds, and every Random LNM draw
    sparse_entries: list[tuple[str, list[dict[str, Any]]]] = [
        (f"{regime}_sparse_s42", s42),
        (f"{regime}_sparse_s43", s43),
    ]
    for s, sp_dir in _discover_regime_seed_dirs(rdir, f"sparse_{regime}_s", required_rel_file="survivors.json"):
        if s in (42, 43):
            continue
        sparse_entries.append((f"{regime}_sparse_s{s}", json.loads((sp_dir / "survivors.json").read_text(encoding="utf-8"))))

    probe_stats: dict[str, Any] = {}
    for label, surv in sparse_entries:
        probe_stats[label] = {
            "rlens": pdc.compute_rlens_18probe_stats(
                surv, down_by_layer, norm_w, w_u, rlens, id_to_str, final_layer=pec.LLAMA31_8B_FINAL_LAYER
            ),
            "jlens": pdc.compute_rlens_18probe_stats(
                surv, down_by_layer, norm_w, w_u, jlens, id_to_str, final_layer=pec.LLAMA31_8B_FINAL_LAYER
            ),
        }

    # 2. Seed-to-seed O(s42, s43) & C(s43 <- s42) + 1,000-draw real-neuron null (preconverted f64 -> ~2s!)
    s42_s43_raw = pec.compute_subspace_coverage_and_overlap(s42, s43, downs_f64, j_by_layer=None, preconverted=True)
    s42_s43_j = pec.compute_subspace_coverage_and_overlap(s42, s43, downs_f64, j_by_layer=jlens_f64, preconverted=True)
    s42_s43_r = pec.compute_subspace_coverage_and_overlap(s42, s43, downs_f64, j_by_layer=rlens_f64, preconverted=True)

    rng = np.random.default_rng(2026)
    n_inter = pec.LLAMA31_8B_INTERMEDIATE
    s43_layer_counts: dict[int, int] = {}
    for x in s43:
        s43_layer_counts[int(x["layer"])] = s43_layer_counts.get(int(x["layer"]), 0) + 1

    null_o_raw, null_o_r, null_c_r = [], [], []
    for _ in range(int(n_null_draws)):
        rand_set = []
        for L, cnt in s43_layer_counts.items():
            picks = rng.choice(n_inter, size=cnt, replace=False)
            for j in picks:
                rand_set.append({"layer": L, "idx": int(j)})
        null_o_raw.append(
            pec.compute_subspace_coverage_and_overlap(s42, rand_set, downs_f64, preconverted=True)["overlap_O_S_R"]
        )
        r_res = pec.compute_subspace_coverage_and_overlap(
            s42, rand_set, downs_f64, j_by_layer=rlens_f64, preconverted=True
        )
        null_o_r.append(r_res["overlap_O_S_R"])
        null_c_r.append(r_res["energy_coverage_C_R_from_S"])

    null_summary = {
        "n_draws": int(n_null_draws),
        "raw_O_obs": s42_s43_raw["overlap_O_S_R"],
        "raw_O_null_mean": round(float(np.mean(null_o_raw)), 6),
        "raw_O_p_emp": round(float((1 + sum(x >= s42_s43_raw["overlap_O_S_R"] for x in null_o_raw)) / (n_null_draws + 1)), 6),
        "rlens_O_obs": s42_s43_r["overlap_O_S_R"],
        "rlens_O_null_mean": round(float(np.mean(null_o_r)), 6),
        "rlens_O_p_emp": round(float((1 + sum(x >= s42_s43_r["overlap_O_S_R"] for x in null_o_r)) / (n_null_draws + 1)), 6),
        "rlens_C_obs": s42_s43_r["energy_coverage_C_R_from_S"],
        "rlens_C_null_mean": round(float(np.mean(null_c_r)), 6),
        "rlens_C_p_emp": round(float((1 + sum(x >= s42_s43_r["energy_coverage_C_R_from_S"] for x in null_c_r)) / (n_null_draws + 1)), 6),
    }

    # 3. Per-Random-LNM draw O(S, R), C(R <- S), 18-probe stats, and Write-Space SVD
    lnm_audit: dict[str, Any] = {}
    norm_w_np = norm_w.numpy().astype(np.float64)
    w_u_np = w_u.numpy().astype(np.float64)

    for m in range(8):
        name = f"{regime}_layer_norm_matched_m{m}"
        sp = rdir / "controls" / name / "survivors.json"
        if not sp.exists():
            continue
        r_surv = json.loads(sp.read_text(encoding="utf-8"))
        svd_r = pec.compute_write_space_svd(r_surv, down_by_layer, j_by_layer=rlens, top_k=5)
        top_dir_tokens = [
            _decode_top_tokens(svd_r["vectors"][k], norm_w_np, w_u_np, tok, top_k=8)
            for k in range(svd_r["vectors"].shape[0])
        ]
        lnm_audit[name] = {
            "rlens_18probe": pdc.compute_rlens_18probe_stats(
                r_surv, down_by_layer, norm_w, w_u, rlens, id_to_str, final_layer=pec.LLAMA31_8B_FINAL_LAYER
            ),
            "vs_s42_raw": pec.compute_subspace_coverage_and_overlap(s42, r_surv, downs_f64, preconverted=True),
            "vs_s42_jlens": pec.compute_subspace_coverage_and_overlap(s42, r_surv, downs_f64, j_by_layer=jlens_f64, preconverted=True),
            "vs_s42_rlens": pec.compute_subspace_coverage_and_overlap(s42, r_surv, downs_f64, j_by_layer=rlens_f64, preconverted=True),
            "vs_s43_rlens": pec.compute_subspace_coverage_and_overlap(s43, r_surv, downs_f64, j_by_layer=rlens_f64, preconverted=True),
            "rlens_write_svd": {
                "singular_values": svd_r["singular_values"],
                "explained_variance_ratio": svd_r["explained_variance_ratio"],
                "participation_ratio": svd_r["participation_ratio"],
                "top_dir_tokens": top_dir_tokens,
            },
        }

    # Also decode top-5 write SVD directions for s42, s43, and any extra discovered sparse seeds
    sparse_svd: dict[str, Any] = {}
    for label, surv in sparse_entries:
        svd_r = pec.compute_write_space_svd(surv, down_by_layer, j_by_layer=rlens, top_k=5)
        sparse_svd[label] = {
            "singular_values": svd_r["singular_values"],
            "explained_variance_ratio": svd_r["explained_variance_ratio"],
            "participation_ratio": svd_r["participation_ratio"],
            "top_dir_tokens": [
                _decode_top_tokens(svd_r["vectors"][k], norm_w_np, w_u_np, tok, top_k=8)
                for k in range(svd_r["vectors"].shape[0])
            ],
        }

    out = {
        "regime": regime,
        "orientation": {"jlens": j_orient, "rlens": r_orient},
        "sparse_18probe": probe_stats,
        "seed_to_seed_overlap": {"raw": s42_s43_raw, "jlens": s42_s43_j, "rlens": s42_s43_r},
        "real_neuron_null": null_summary,
        "sparse_write_svd": sparse_svd,
        "random_lnm_audit": lnm_audit,
    }
    out_path = rdir / "analysis" / "lens_subspace_audit.json"
    pdc.write_json_atomic(out_path, out)
    if mirror_root:
        pec.mirror_file_bytes(out_path, mirror_root / regime / "analysis" / "lens_subspace_audit.json")
    print(f"[DONE lenses:{regime}] null={null_summary}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Analysis Suite: val473 CE decomp + CPU Exp A/B/C + J/R-Lens Audit")
    ap.add_argument("--regime", choices=pec.PHASE_E_ANALYZE_REGIMES, required=True)
    ap.add_argument("--only", default="ce_decomp,behavior,lenses", help="Comma-separated stages: ce_decomp,dense_kl,behavior,lenses")
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--lens-dir", type=Path, default=Path("/root/lenses"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--gsm8k-test-parquet", type=Path, default=None)
    ap.add_argument("--kl-max-items", type=int, default=200)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--n-null-draws", type=int, default=1000)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    stages = {s.strip() for s in args.only.split(",") if s.strip()}
    if "ce_decomp" in stages:
        run_val_ce_decomposition(
            regime=args.regime,
            model_dir=args.model_dir,
            data_dir=args.data_dir,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            n_bootstrap=args.n_bootstrap,
        )
    if "dense_kl" in stages:
        run_dense_forward_kl(
            regime=args.regime,
            model_dir=args.model_dir,
            data_dir=args.data_dir,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            kl_max_items=args.kl_max_items,
            n_bootstrap=min(2000, int(args.n_bootstrap)),
        )
    if "behavior" in stages:
        pq_path = args.gsm8k_test_parquet
        if pq_path is None:
            from huggingface_hub import hf_hub_download

            pq_path = Path(
                hf_hub_download(
                    repo_id=pec.GSM8K_REPO,
                    repo_type="dataset",
                    revision=pec.GSM8K_REV,
                    filename=pec.GSM8K_TEST_PARQUET,
                    cache_dir="/root/.hf_cache",
                    token=pec.resolve_hf_token(),
                )
            )
        run_behavioral_abc(
            regime=args.regime,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            gsm8k_test_parquet=pq_path,
        )
    if "lenses" in stages:
        run_lens_and_subspace_audit(
            regime=args.regime,
            model_dir=args.model_dir,
            lens_dir=args.lens_dir,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            n_null_draws=args.n_null_draws,
        )

    if args.upload_hf:
        pec.upload_folder_to_hf(
            args.work_root / args.regime / "analysis",
            path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/analysis",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
