#!/usr/bin/env python3
"""Phase E Evaluation Engine: Persistent vLLM BF16 LoRA Evaluator, PyTorch Parity Gate & Track 2 Gate.

Modes:
  - ``parity_gate``: 150-question PyTorch BF16 vs vLLM BF16 parity check on dense_gold & gold_sparse_s42
    (SPEC.md §3.2; asserts |Δacc| <= 1.5 pp and |Δlen| <= 8.0 tokens).
  - ``gold``: Full test-1319 (+ MATH-500 OOD) across all 14 Gold track models (base + dense + 2 sparse +
    2 reset-L0 + 8 random LNM) in a single persistent vLLM engine (~15 min GSM8K + ~15 min MATH-500).
  - ``k2_gate``: Evaluates base (if not already cached) + dense_k2 on test-1319 (+ MATH-500), runs the
    pre-specified Go/No-Go gate (SPEC.md §4.5), writes track2_gate.json (exit 10 on BORDERLINE_PAUSE).
  - ``k2_full``: Full test-1319 (+ MATH-500 OOD) across all 14 Sampling-SFT k=2 models (after GO).

Output model directory names match ``scripts/analyze_test1319_behavior.py`` verbatim so CPU Exp A/B/C
runs directly without renaming.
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
from scripts import run_phase_e_headroom_probe as probe  # noqa: E402


def _discover_reset_control_seeds(
    regime: str,
    work_root: Path,
    mirror_root: Path | None,
    *,
    explicit_seeds: Sequence[int] | None = None,
    default_seeds: Sequence[int] = (42, 43),
) -> list[int]:
    """Return sorted ``reset_l0`` control seeds (explicit override, or defaults + discovered sealed units)."""
    if explicit_seeds:
        return sorted({int(s) for s in explicit_seeds})
    seeds: set[int] = {int(s) for s in default_seeds}
    pat = re.compile(rf"^{re.escape(regime)}_reset_l0_s(\d+)$")

    local_cdir = work_root / regime / "controls"
    if local_cdir.is_dir():
        for sub in local_cdir.iterdir():
            if not sub.is_dir():
                continue
            m = pat.match(sub.name)
            if m and (sub / "lora_export" / "adapter_model.safetensors").is_file():
                seeds.add(int(m.group(1)))

    if mirror_root is not None:
        mirror_cdir = mirror_root / regime / "controls"
        if mirror_cdir.is_dir():
            for sub in mirror_cdir.iterdir():
                if not sub.is_dir():
                    continue
                m = pat.match(sub.name)
                if m and (sub / "complete.json").is_file() and (sub / "lora_export" / "adapter_model.safetensors").is_file():
                    seeds.add(int(m.group(1)))

    return sorted(seeds)


def _merge_eval_summaries(
    bench_root: Path,
    mirror_bench: Path | None,
    current_summaries: Mapping[str, Mapping[str, Any]],
    *,
    strip_per_item: bool = False,
) -> dict[str, Any]:
    """Merge current evaluation summaries with all sealed sibling model dirs on local or mirror disk.

    Precedence: current run > local ``bench_root`` > ``mirror_bench``.
    Unsealed directories (missing ``complete.json`` or ``summary.json``) are ignored.
    """
    merged: dict[str, Any] = {}
    for root in (mirror_bench, bench_root):
        if root is None or not root.is_dir():
            continue
        for sub in sorted(root.iterdir()):
            if not sub.is_dir():
                continue
            if not ((sub / "complete.json").is_file() and (sub / "summary.json").is_file()):
                continue
            try:
                rec = json.loads((sub / "summary.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(rec, dict):
                merged[sub.name] = {k: v for k, v in rec.items() if k != "per_item"} if strip_per_item else rec

    for name, rec in current_summaries.items():
        merged[str(name)] = {k: v for k, v in rec.items() if k != "per_item"} if strip_per_item else dict(rec)

    return {k: merged[k] for k in sorted(merged.keys())}


def _build_track_model_specs(
    regime: str,
    work_root: Path,
    *,
    gate_only: bool = False,
    sparse_only: bool = False,
    scout_mode: bool = False,
    expected_n_random: int = 8,
    mirror_root: Path | None = None,
    control_seeds: Sequence[int] | None = None,
    sparse_seeds: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    if scout_mode:
        return [
            {"name": "base", "lora_dir": None, "rewire_state": None, "kind": "base"},
            {
                "name": "dense_gold",
                "lora_dir": work_root / "gold" / "dense_gold" / "adapter",
                "rewire_state": None,
                "kind": "dense_lora",
            },
            {
                "name": "dense_k2",
                "lora_dir": work_root / "k2" / "dense_k2" / "adapter",
                "rewire_state": None,
                "kind": "dense_lora",
            },
        ]

    rdir = work_root / regime
    specs: list[dict[str, Any]] = [
        {"name": "base", "lora_dir": None, "rewire_state": None, "kind": "base"},
        {
            "name": f"dense_{regime}",
            "lora_dir": rdir / f"dense_{regime}" / "adapter",
            "rewire_state": None,
            "kind": "dense_lora",
        },
    ]
    if gate_only:
        return specs

    sp_seeds = sorted({int(s) for s in sparse_seeds}) if sparse_seeds else [42, 43]
    for s in sp_seeds:
        sdir = rdir / f"sparse_{regime}_s{s}"
        specs.append({
            "name": f"{regime}_sparse_s{s}",
            "lora_dir": sdir / "lora_export",
            "rewire_state": sdir / "rewire_state.safetensors",
            "kind": "sparse_l0",
        })
    if sparse_only:
        return specs
    cdir = rdir / "controls"
    ctrl_seeds = _discover_reset_control_seeds(
        regime, work_root, mirror_root, explicit_seeds=control_seeds
    )
    for s in ctrl_seeds:
        d = cdir / f"{regime}_reset_l0_s{s}"
        if not (d / "lora_export" / "adapter_model.safetensors").exists() and mirror_root is not None:
            pec.ensure_unit_present_from_mirror(
                d,
                mirror_root / regime / "controls" / d.name,
                required_rel_files=("lora_export/adapter_model.safetensors",),
            )
        specs.append({
            "name": f"{regime}_reset_l0_s{s}",
            "lora_dir": d / "lora_export",
            "rewire_state": d / "rewire_state.safetensors",
            "kind": "reset_l0",
        })
    # P2-3 fix: require ALL expected_n_random draws (never silently skip missing draws!)
    # Restore missing control LoRA exports from mirror_root on fresh Pods before checking.
    missing_rand: list[str] = []
    for m in range(int(expected_n_random)):
        d = cdir / f"{regime}_layer_norm_matched_m{m}"
        if not (d / "lora_export" / "adapter_model.safetensors").exists() and mirror_root is not None:
            pec.ensure_unit_present_from_mirror(
                d,
                mirror_root / regime / "controls" / d.name,
                required_rel_files=("lora_export/adapter_model.safetensors",),
            )
        if not (d / "lora_export" / "adapter_model.safetensors").exists():
            missing_rand.append(str(d))
        else:
            specs.append({
                "name": f"{regime}_layer_norm_matched_m{m}",
                "lora_dir": d / "lora_export",
                "rewire_state": d / "rewire_state.safetensors",
                "kind": "random_lnm",
            })
    if missing_rand:
        raise FileNotFoundError(
            f"Missing {len(missing_rand)}/{expected_n_random} required random controls for {regime}: {missing_rand}"
        )
    return specs


def _items_to_vllm_prompt_inputs(items: list[dict[str, Any]], tokenizer: Any | None = None) -> list[dict[str, list[int]]]:
    """Build single-BOS ``{'prompt_token_ids': ...}`` inputs for vLLM (P1-1)."""
    out: list[dict[str, list[int]]] = []
    for it in items:
        if "prompt_ids" in it and it["prompt_ids"]:
            ids = [int(x) for x in it["prompt_ids"]]
            if len(ids) < 2 or ids[0] != pec.LLAMA3_BOS_ID or ids[1] == pec.LLAMA3_BOS_ID:
                raise AssertionError(f"Item {it.get('id')}: invalid prompt_ids prefix {ids[:4]}")
            out.append({"prompt_token_ids": ids})
        else:
            if tokenizer is None:
                raise ValueError(f"Item {it.get('id')} lacks prompt_ids and no tokenizer was supplied")
            out.append({"prompt_token_ids": pec.encode_llama3_prompt_ids(tokenizer, it["prompt"])})
    return out


def _eval_gsm8k_vllm(
    llm: Any,
    items: list[dict[str, Any]],
    *,
    lora_request: Any,
    max_tokens: int,
    tokenizer: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    from vllm import SamplingParams

    prompt_inputs = _items_to_vllm_prompt_inputs(items, tokenizer=tokenizer)
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=int(max_tokens),
        stop_token_ids=list(pec.LLAMA3_STOP_IDS),
    )
    t0 = time.time()
    outputs = llm.generate(prompt_inputs, sp, lora_request=lora_request)
    pec.assert_vllm_output_single_bos(outputs)
    wall = time.time() - t0

    records: list[dict[str, Any]] = []
    for it, out in zip(items, outputs):
        comp = out.outputs[0]
        tids = list(comp.token_ids)
        capped = (len(tids) >= max_tokens) and (str(comp.finish_reason) == "length")
        records.append({
            "id": it["id"],
            "source_index": it["source_index"],
            "gold": it["gold"],
            "tokens": len(tids),
            "stop_reason": "cap" if capped else str(comp.finish_reason),
            "capped": bool(capped),
            "text": str(comp.text),
        })

    agg = pdc.score_dual(records, strict_invariants=False, min_tokens_mean=10.0)
    # P1-4 fix: record miss IDs here; do NOT abort before caller saves responses & summary!
    miss_ids = [r["id"] for r in agg["per_item"] if r["v3_correct"] and not r["true_math_correct"]]
    agg["v3_ok_tm_miss_ids"] = miss_ids
    return records, agg, wall


def _eval_math500_vllm(
    llm: Any,
    items: list[dict[str, Any]],
    *,
    lora_request: Any,
    max_tokens: int,
    tokenizer: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    from vllm import SamplingParams

    prompt_inputs = _items_to_vllm_prompt_inputs(items, tokenizer=tokenizer)
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=int(max_tokens),
        stop_token_ids=list(pec.LLAMA3_STOP_IDS),
    )
    t0 = time.time()
    outputs = llm.generate(prompt_inputs, sp, lora_request=lora_request)
    pec.assert_vllm_output_single_bos(outputs)
    wall = time.time() - t0

    records: list[dict[str, Any]] = []
    by_lvl: dict[int, list[int]] = {}
    for it, out in zip(items, outputs):
        comp = out.outputs[0]
        tids = list(comp.token_ids)
        capped = (len(tids) >= max_tokens) and (str(comp.finish_reason) == "length")
        ok, pred_ext = probe.math500_answers_match(str(comp.text), str(it["answer"]), capped=capped)
        lvl = int(it.get("level", 0))
        by_lvl.setdefault(lvl, []).append(int(ok))
        records.append({
            "id": it["id"],
            "level": lvl,
            "subject": it.get("subject", ""),
            "answer": it["answer"],
            "pred_extracted": pred_ext,
            "correct": bool(ok),
            "tokens": len(tids),
            "capped": bool(capped),
            "text": str(comp.text),
        })

    n = len(records)
    correct = sum(int(r["correct"]) for r in records)
    summary = {
        "n": n,
        "correct": int(correct),
        "acc": round(correct / max(n, 1), 6),
        "tokens_mean": round(float(np.mean([r["tokens"] for r in records])), 2),
        "capped": int(sum(int(r["capped"]) for r in records)),
        "by_level": {
            f"L{lvl}": {"n": len(vals), "acc": round(float(np.mean(vals)), 4)}
            for lvl, vals in sorted(by_lvl.items())
        },
        "wall_sec": round(wall, 2),
    }
    return records, summary, wall


def _run_pytorch_vs_vllm_parity_gate(
    *,
    model_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    gsm8k_items: list[dict[str, Any]],
    n_parity: int,
    max_tokens: int,
    gpu_memory_utilization: float,
) -> dict[str, Any]:
    """SPEC.md §3.2: Evaluate 150 GSM8K questions in BOTH PyTorch BF16 and vLLM BF16 on
    dense_gold and gold_sparse_s42, asserting |Δacc| <= 1.5 pp and |Δlen| <= 8.0 tokens.
    """
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    subset = gsm8k_items[: int(n_parity)]
    targets = [
        {
            "name": "dense_gold",
            "lora_dir": work_root / "gold" / "dense_gold" / "adapter",
            "rewire_state": None,
        },
        {
            "name": "gold_sparse_s42",
            "lora_dir": work_root / "gold" / "sparse_gold_s42" / "lora_export",
            "rewire_state": work_root / "gold" / "sparse_gold_s42" / "rewire_state.safetensors",
        },
    ]

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = pec.LLAMA3_END_OF_TEXT_ID

    pt_results: dict[str, dict[str, Any]] = {}
    for tgt in targets:
        print(f"[parity_gate:PyTorch BF16] Evaluating {tgt['name']} on {len(subset)} Qs ...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to("cuda")
        if tgt["rewire_state"] is not None:
            pec.install_fast_rewire(base, rank=1, seed=42)
            pec.load_fast_rewire_state(base, tgt["rewire_state"])
            pec.set_fast_rewire_gate(base, None)
            m = base
        else:
            m = PeftModel.from_pretrained(base, str(tgt["lora_dir"]))
        m.eval()

        recs: list[dict[str, Any]] = []
        bs = 16
        with torch.inference_mode():
            for st in range(0, len(subset), bs):
                chunk = subset[st : st + bs]
                enc = tok([c["prompt"] for c in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
                in_ids = enc["input_ids"].to("cuda")
                in_mask = enc["attention_mask"].to("cuda")
                prompt_len = in_ids.shape[1]
                gen = m.generate(
                    input_ids=in_ids,
                    attention_mask=in_mask,
                    do_sample=False,
                    max_new_tokens=int(max_tokens),
                    eos_token_id=list(pec.LLAMA3_STOP_IDS),
                    pad_token_id=int(tok.pad_token_id),
                    use_cache=True,
                )
                for row_i, item in enumerate(chunk):
                    comp_ids = gen[row_i, prompt_len:].tolist()
                    # Trim after first stop token
                    for cut_i, tid in enumerate(comp_ids):
                        if tid in pec.LLAMA3_STOP_IDS:
                            comp_ids = comp_ids[:cut_i]
                            break
                    capped = len(comp_ids) >= max_tokens
                    text = tok.decode(comp_ids, skip_special_tokens=True)
                    recs.append({
                        "id": item["id"],
                        "gold": item["gold"],
                        "tokens": len(comp_ids),
                        "capped": capped,
                        "text": text,
                    })
        agg = pdc.score_dual(recs, strict_invariants=False, min_tokens_mean=10.0)
        pt_results[tgt["name"]] = {
            "tm_acc": agg["true_math_acc"],
            "v3_acc": agg["v3_acc"],
            "tokens_mean": agg["tokens_mean"],
            "per_item_tm": {r["id"]: int(r["true_math_correct"]) for r in agg["per_item"]},
        }
        del m, base
        gc.collect()
        torch.cuda.empty_cache()

    # Now evaluate exact same 150 Qs in vLLM BF16 with LoRA
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=8,
        max_model_len=2560,
        gpu_memory_utilization=float(gpu_memory_utilization),
    )
    comparisons: dict[str, Any] = {}
    all_ok = True
    for idx, tgt in enumerate(targets, start=1):
        lr = LoRARequest(tgt["name"], idx, str(tgt["lora_dir"]))
        _, vagg, wall = _eval_gsm8k_vllm(llm, subset, lora_request=lr, max_tokens=max_tokens, tokenizer=tok)
        pt = pt_results[tgt["name"]]
        v_tm = {r["id"]: int(r["true_math_correct"]) for r in vagg["per_item"]}
        agree = sum(int(v_tm[k] == pt["per_item_tm"][k]) for k in v_tm) / max(len(v_tm), 1)
        acc_diff = abs(float(vagg["true_math_acc"]) - float(pt["tm_acc"]))
        len_diff = abs(float(vagg["tokens_mean"]) - float(pt["tokens_mean"]))
        passed = bool(acc_diff <= 0.015 and len_diff <= 8.0)
        all_ok = all_ok and passed
        comparisons[tgt["name"]] = {
            "n": len(subset),
            "pt_tm_acc": pt["tm_acc"],
            "vllm_tm_acc": vagg["true_math_acc"],
            "abs_acc_diff": round(acc_diff, 6),
            "pt_tokens_mean": pt["tokens_mean"],
            "vllm_tokens_mean": vagg["tokens_mean"],
            "abs_len_diff": round(len_diff, 3),
            "item_tm_agreement": round(agree, 6),
            "vllm_wall_sec": round(wall, 2),
            "passed": passed,
        }
        print(
            f"[parity_gate] {tgt['name']}: PT={100*pt['tm_acc']:.2f}% ({pt['tokens_mean']:.1f}t) vs "
            f"vLLM={100*vagg['true_math_acc']:.2f}% ({vagg['tokens_mean']:.1f}t) | "
            f"agree={100*agree:.2f}% | passed={passed}",
            flush=True,
        )
    del llm

    report = {"n_parity": len(subset), "all_passed": all_ok, "models": comparisons}
    out_path = work_root / "gold" / "parity_gate.json"
    pdc.write_json_atomic(out_path, report)
    if mirror_root:
        pec.mirror_file_bytes(out_path, mirror_root / "gold" / "parity_gate.json")
    if not all_ok:
        raise AssertionError(f"PyTorch-vs-vLLM parity gate FAILED: {json.dumps(report, indent=2)}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E vLLM BF16 LoRA Evaluator, Parity Gate, Scout & Track 2 Gate")
    ap.add_argument(
        "--mode",
        choices=pec.PHASE_E_VLLM_EVAL_MODES,
        required=True,
    )
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--gsm8k-max-tokens", type=int, default=1024)
    ap.add_argument("--math500-max-tokens", type=int, default=1536)
    ap.add_argument("--skip-math500", action="store_true")
    ap.add_argument("--n-parity", type=int, default=150)
    ap.add_argument("--expected-n-random", type=int, default=8)
    ap.add_argument("--control-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--sparse-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--override-k2-gate", action="store_true")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    mode_info = pec.parse_vllm_eval_mode(args.mode)
    if mode_info["requires_gate_check"]:
        pec.assert_regime_gate_allows_full(
            mode_info["regime"], args.work_root, args.mirror_root, override_gate=args.override_k2_gate
        )

    gsm8k_path = args.data_dir / "gsm8k_test1319.jsonl"
    math500_path = args.data_dir / "math500_test.jsonl"
    if args.mirror_root is not None:
        pec.ensure_file_present_from_mirror(gsm8k_path, args.mirror_root / "data" / "gsm8k_test1319.jsonl")
        if not args.skip_math500:
            pec.ensure_file_present_from_mirror(math500_path, args.mirror_root / "data" / "math500_test.jsonl")
    gsm8k_items = pdc.load_items_or_sequences(gsm8k_path)
    math500_items = pdc.load_items_or_sequences(math500_path) if (not args.skip_math500 and math500_path.exists()) else []
    gsm8k_sha = pec.file_sha256(gsm8k_path)
    math500_sha = pec.file_sha256(math500_path) if math500_items else None

    if mode_info["is_parity_gate"]:
        pec.ensure_base_model_present(args.model_dir)
        _run_pytorch_vs_vllm_parity_gate(
            model_dir=args.model_dir,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            gsm8k_items=gsm8k_items,
            n_parity=args.n_parity,
            max_tokens=args.gsm8k_max_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        return 0

    regime = mode_info["regime"]
    specs = _build_track_model_specs(
        regime,
        args.work_root,
        gate_only=mode_info["gate_only"],
        sparse_only=mode_info["sparse_only"],
        scout_mode=mode_info["scout_mode"],
        expected_n_random=args.expected_n_random,
        mirror_root=args.mirror_root,
        control_seeds=args.control_seeds,
        sparse_seeds=args.sparse_seeds,
    )

    # Restore missing LoRA units from mirror on a fresh pod before verifying every expected LoRA directory
    for sp in specs:
        if sp["lora_dir"] is not None:
            lpath = Path(sp["lora_dir"])
            if not (lpath / "adapter_model.safetensors").exists() and args.mirror_root is not None:
                unit_local = lpath.parent
                try:
                    rel_unit = unit_local.relative_to(args.work_root)
                    pec.ensure_unit_present_from_mirror(
                        unit_local,
                        args.mirror_root / rel_unit,
                        required_rel_files=(f"{lpath.name}/adapter_model.safetensors",),
                    )
                except ValueError:
                    pass
            if not (lpath / "adapter_model.safetensors").exists():
                raise FileNotFoundError(f"Missing LoRA weights for {sp['name']}: {sp['lora_dir']}")

    eval_root = args.work_root / regime / "eval_test1319"
    math_root = args.work_root / regime / "eval_math500"
    mirror_eval = (args.mirror_root / regime / "eval_test1319") if args.mirror_root else None
    mirror_math = (args.mirror_root / regime / "eval_math500") if args.mirror_root else None

    # Check which models still need work before spinning up vLLM
    def _model_id(sp: dict[str, Any], bench: str, data_sha: str, max_tok: int) -> str:
        lora_sha = pec.dir_safetensors_sha256(sp["lora_dir"]) if sp["lora_dir"] is not None else "base_none"
        return pec.compute_identity_sha256({
            "stage": f"phase_e_vllm_eval_{bench}_v2_single_bos",
            "model_rev": pec.LLAMA31_8B_REV,
            "name": sp["name"],
            "lora_sha256": lora_sha,
            "data_sha256": data_sha,
            "max_tokens": int(max_tok),
            "prompt_template_sha256": pec.EXPECTED_PROMPT_TEMPLATE_SHA256,
        })

    pending_any = False
    for sp in specs:
        gid = _model_id(sp, "gsm8k", gsm8k_sha, args.gsm8k_max_tokens)
        m_eval_sub = (mirror_eval / sp["name"]) if mirror_eval else None
        if not pec.restore_from_mirror_if_needed(
            eval_root / sp["name"], m_eval_sub, expected_identity_sha256=gid, required_n=len(gsm8k_items)
        ):
            pending_any = True
        if math500_items:
            mid = _model_id(sp, "math500", str(math500_sha), args.math500_max_tokens)
            m_math_sub = (mirror_math / sp["name"]) if mirror_math else None
            if not pec.restore_from_mirror_if_needed(
                math_root / sp["name"], m_math_sub, expected_identity_sha256=mid, required_n=len(math500_items)
            ):
                pending_any = True

    llm = None
    LoRARequest = None
    tokenizer = None
    if pending_any:
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest as _LoRARequest

        pec.ensure_base_model_present(args.model_dir)
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        LoRARequest = _LoRARequest
        print(f"[vllm_eval:{args.mode}] Initializing persistent vLLM BF16 LoRA engine (max_lora_rank=8) for {len(specs)} models ...", flush=True)
        llm = LLM(
            model=str(args.model_dir),
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=8,
            max_model_len=2560,
            gpu_memory_utilization=float(args.gpu_memory_utilization),
        )

    gsm8k_summaries: dict[str, Any] = {}
    math500_summaries: dict[str, Any] = {}

    for idx, sp in enumerate(specs, start=1):
        name = sp["name"]
        lora_req = LoRARequest(name, idx, str(sp["lora_dir"])) if (LoRARequest is not None and sp["lora_dir"] is not None) else None
        lora_sha = pec.dir_safetensors_sha256(sp["lora_dir"]) if sp["lora_dir"] is not None else "base_none"

        # 1. GSM8K test-1319
        mdir = eval_root / name
        gid = _model_id(sp, "gsm8k", gsm8k_sha, args.gsm8k_max_tokens)
        if pec.is_unit_complete(mdir, expected_identity_sha256=gid, required_n=len(gsm8k_items)):
            s_prev = json.loads((mdir / "summary.json").read_text(encoding="utf-8"))
            gsm8k_summaries[name] = {k: v for k, v in s_prev.items() if k != "per_item"}
            print(f"  [{idx}/{len(specs)}] SKIP gsm8k:{name:28s} | TM={100*s_prev['true_math_acc']:6.2f}% | len={s_prev['tokens_mean']:.1f}", flush=True)
        else:
            pec.invalidate_unit_completion(mdir)
            mdir.mkdir(parents=True, exist_ok=True)
            recs, agg, wall = _eval_gsm8k_vllm(
                llm, gsm8k_items, lora_request=lora_req, max_tokens=args.gsm8k_max_tokens, tokenizer=tokenizer
            )
            per_item_map = {r["id"]: r for r in agg["per_item"]}
            for r in recs:
                pi = per_item_map[r["id"]]
                r["v3_correct"] = pi["v3_correct"]
                r["true_math_correct"] = pi["true_math_correct"]
                r["tm_rule"] = pi["tm_rule"]
            pdc.write_jsonl_atomic(mdir / "responses.jsonl", recs)
            # P1-2 fix: KEEP per_item inside per-model summary.json so analyze_test1319_behavior.py works!
            summary_full = dict(agg)
            summary_full.update({
                "name": name,
                "kind": sp["kind"],
                "identity_sha256": gid,
                "lora_sha256": lora_sha,
                "wall_sec": round(wall, 2),
            })
            cfg_out = {
                "name": name,
                "model_rev": pec.LLAMA31_8B_REV,
                "lora_dir": str(sp["lora_dir"]) if sp["lora_dir"] else None,
                "lora_sha256": lora_sha,
                "data_sha256": gsm8k_sha,
                "max_tokens": args.gsm8k_max_tokens,
                "prompt_template_sha256": pec.EXPECTED_PROMPT_TEMPLATE_SHA256,
                "identity_sha256": gid,
            }
            pdc.write_json_atomic(mdir / "config.json", cfg_out)
            pdc.write_json_atomic(mdir / "summary.json", summary_full)
            # P1-4 fix: save & mirror responses + summary BEFORE checking v3_ok_tm_miss > 5 (never write complete.json on fail!)
            if mirror_eval:
                pec.mirror_dir_bytes(mdir, mirror_eval / name)
            miss_ids = summary_full.get("v3_ok_tm_miss_ids", [])
            if len(miss_ids) > 5:
                raise AssertionError(
                    f"{name}: v3_ok_tm_miss={len(miss_ids)} > 5 on GSM8K eval (responses saved to {mdir}): {miss_ids[:10]}"
                )
            pec.mark_unit_complete(mdir, identity_sha256=gid, payload={"n": len(recs), "true_math_acc": summary_full["true_math_acc"]})
            if mirror_eval:
                pec.mirror_dir_bytes(mdir, mirror_eval / name)
            gsm8k_summaries[name] = {k: v for k, v in summary_full.items() if k != "per_item"}
            print(
                f"  [{idx}/{len(specs)}] gsm8k:{name:28s} | TM={100*summary_full['true_math_acc']:6.2f}% "
                f"({summary_full['true_math_correct']}/{summary_full['n']}) | v3={100*summary_full['v3_acc']:6.2f}% "
                f"| len={summary_full['tokens_mean']:5.1f} | cap={summary_full['capped']:2d} | {wall:.1f}s",
                flush=True,
            )

        # 2. MATH-500 OOD
        if math500_items:
            odir = math_root / name
            mid = _model_id(sp, "math500", str(math500_sha), args.math500_max_tokens)
            if pec.is_unit_complete(odir, expected_identity_sha256=mid, required_n=len(math500_items)):
                m_prev = json.loads((odir / "summary.json").read_text(encoding="utf-8"))
                math500_summaries[name] = m_prev
                print(f"  [{idx}/{len(specs)}] SKIP math500:{name:26s} | acc={100*m_prev['acc']:6.2f}%", flush=True)
            else:
                pec.invalidate_unit_completion(odir)
                odir.mkdir(parents=True, exist_ok=True)
                mrecs, msum, mwall = _eval_math500_vllm(
                    llm, math500_items, lora_request=lora_req, max_tokens=args.math500_max_tokens, tokenizer=tokenizer
                )
                msum.update({"name": name, "kind": sp["kind"], "identity_sha256": mid, "lora_sha256": lora_sha})
                mcfg = {
                    "name": name,
                    "benchmark": "math500",
                    "model_rev": pec.LLAMA31_8B_REV,
                    "lora_dir": str(sp["lora_dir"]) if sp["lora_dir"] else None,
                    "lora_sha256": lora_sha,
                    "data_sha256": math500_sha,
                    "max_tokens": args.math500_max_tokens,
                    "prompt_template_sha256": pec.EXPECTED_PROMPT_TEMPLATE_SHA256,
                    "identity_sha256": mid,
                }
                pdc.write_json_atomic(odir / "config.json", mcfg)
                pdc.write_jsonl_atomic(odir / "responses.jsonl", mrecs)
                pdc.write_json_atomic(odir / "summary.json", msum)
                pec.mark_unit_complete(odir, identity_sha256=mid, payload={"n": len(mrecs), "acc": msum["acc"]})
                math500_summaries[name] = msum
                if mirror_math:
                    pec.mirror_dir_bytes(odir, mirror_math / name)
                print(
                    f"  [{idx}/{len(specs)}] math500:{name:26s} | acc={100*msum['acc']:6.2f}% "
                    f"({msum['correct']}/{msum['n']}) | len={msum['tokens_mean']:5.1f} | {mwall:.1f}s",
                    flush=True,
                )

    if llm is not None:
        del llm

    merged_gsm8k = _merge_eval_summaries(eval_root, mirror_eval, gsm8k_summaries, strip_per_item=True)
    pdc.write_json_atomic(eval_root / "test1319_summary.json", {"regime": regime, "models": merged_gsm8k})
    if mirror_eval:
        pec.mirror_file_bytes(eval_root / "test1319_summary.json", mirror_eval / "test1319_summary.json")
    if math500_summaries:
        merged_math500 = _merge_eval_summaries(math_root, mirror_math, math500_summaries, strip_per_item=False)
        pdc.write_json_atomic(math_root / "math500_summary.json", {"regime": regime, "models": merged_math500})
        if mirror_math:
            pec.mirror_file_bytes(math_root / "math500_summary.json", mirror_math / "math500_summary.json")

    if args.upload_hf:
        pec.upload_folder_to_hf(eval_root, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{regime}/eval_test1319")
        if math500_summaries:
            pec.upload_folder_to_hf(math_root, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{regime}/eval_math500")

    # Track 2 / gated regime Go/No-Go Gate (SPEC.md §4.5)
    if mode_info["gate_only"] or mode_info["scout_mode"]:
        dense_key = "dense_k2" if mode_info["scout_mode"] else f"dense_{regime}"
        base_rows = pdc.load_items_or_sequences(eval_root / "base" / "responses.jsonl")
        dense_rows = pdc.load_items_or_sequences(eval_root / dense_key / "responses.jsonl")
        b_map = {r["id"]: int(bool(r["true_math_correct"])) for r in base_rows}
        d_map = {r["id"]: int(bool(r["true_math_correct"])) for r in dense_rows}
        qids = sorted(b_map.keys())
        gate = pec.evaluate_track2_gate([b_map[q] for q in qids], [d_map[q] for q in qids])
        if math500_summaries and "base" in math500_summaries and dense_key in math500_summaries:
            gate["math500_base_acc"] = math500_summaries["base"]["acc"]
            gate[f"math500_{dense_key}_acc"] = math500_summaries[dense_key]["acc"]
            gate["math500_delta_pp"] = round(
                100.0 * (math500_summaries[dense_key]["acc"] - math500_summaries["base"]["acc"]), 2
            )
        gate_subdir = "k2" if mode_info["scout_mode"] else regime
        gate_fname = "track2_gate.json" if mode_info["scout_mode"] else str(pec.get_regime_spec(regime)["gate_file"])
        gate_path = args.work_root / gate_subdir / gate_fname
        pdc.write_json_atomic(gate_path, gate)
        if args.mirror_root:
            pec.mirror_file_bytes(gate_path, args.mirror_root / gate_subdir / gate_fname)
        if args.upload_hf and not mode_info["scout_mode"]:
            pec.upload_file_to_hf(gate_path, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{gate_subdir}/{gate_fname}")
        if mode_info["scout_mode"]:
            gold_rows = pdc.load_items_or_sequences(eval_root / "dense_gold" / "responses.jsonl")
            g_map = {r["id"]: int(bool(r["true_math_correct"])) for r in gold_rows}
            gold_gate = pec.evaluate_track2_gate([b_map[q] for q in qids], [g_map[q] for q in qids])
            scout_out = {
                "gsm8k_test1319": gsm8k_summaries,
                "math500_ood": math500_summaries,
                "dense_gold_vs_base": gold_gate,
                "dense_k2_vs_base_gate": gate,
            }
            pdc.write_json_atomic(args.work_root / "scout" / "scout_summary.json", scout_out)
            if args.mirror_root:
                pec.mirror_file_bytes(args.work_root / "scout" / "scout_summary.json", args.mirror_root / "scout" / "scout_summary.json")
            if args.upload_hf:
                pec.upload_file_to_hf(args.work_root / "scout" / "scout_summary.json", path_in_repo=f"{pec.HF_BACKUP_PREFIX}/scout/scout_summary.json")
                pec.upload_file_to_hf(gate_path, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/k2/track2_gate.json")
            print(
                "\n================================================================\n"
                f"[PHASE E SCOUT] Base={100*gate['base_acc']:.2f}% | "
                f"Dense Gold={100*gold_gate['dense_acc']:.2f}% ({gold_gate['delta_tm_pp']:+.2f} pp) | "
                f"Dense k=2={100*gate['dense_acc']:.2f}% ({gate['delta_tm_pp']:+.2f} pp, gate={gate['decision']})\n"
                "================================================================",
                flush=True,
            )
            return 0
        banner_title = f"{regime.upper()} GATE"
        print(
            "\n================================================================\n"
            f"[{banner_title}] decision={gate['decision']} | "
            f"base={100*gate['base_acc']:.2f}% -> {dense_key}={100*gate['dense_acc']:.2f}% "
            f"(Δ={gate['delta_tm_pp']:+.2f} pp, F={gate['fixes']}, R={gate['regressions']}, "
            f"p_mcnemar_gt={gate['p_mcnemar_greater']:.4f})\n"
            "================================================================",
            flush=True,
        )
        return int(gate["recommended_exit_code"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
