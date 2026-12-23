#!/usr/bin/env python3
"""Phase E Stage 1: Deterministic Data Preparation & k=2 Rollout Generation.

Builds and locks on local NVMe (and mirrors to /workspace + optional HF upload):
  1. Deterministic 7,000 / 473 split of pinned openai/gsm8k train (seed=2026) + zero-overlap test-1319 guard.
  2. Tokenized Gold train-7000 & val-473 JSONLs (single BOS=128000, single <|eot_id|>=128009, completion-only).
  3. Full GSM8K test-1319 prompt/gold JSONL + MATH-500 OOD JSONL.
  4. vLLM BF16 k=2 rollouts (T=0.7, top_p=0.95, seed=2026) on all 7,000 train + 473 val prompts ->
     True-Math first-correct filter -> tokenized k2_train.jsonl & k2_val.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import phase_e_common as pec  # noqa: E402


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(path))
    return tbl.to_pylist()


def _download_pinned_assets(
    *,
    model_dir: Path,
    cache_dir: Path,
    token: str | None,
    download_lenses: bool,
    lens_dir: Path,
) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download, snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    if not (model_dir / "config.json").exists():
        print(f"[download] {pec.LLAMA31_8B_REPO}@{pec.LLAMA31_8B_REV[:8]} -> {model_dir}", flush=True)
        snapshot_download(
            repo_id=pec.LLAMA31_8B_REPO,
            revision=pec.LLAMA31_8B_REV,
            local_dir=str(model_dir),
            cache_dir=str(cache_dir),
            token=token,
        )

    train_pq = Path(
        hf_hub_download(
            repo_id=pec.GSM8K_REPO,
            repo_type="dataset",
            revision=pec.GSM8K_REV,
            filename=pec.GSM8K_TRAIN_PARQUET,
            cache_dir=str(cache_dir),
            token=token,
        )
    )
    test_pq = Path(
        hf_hub_download(
            repo_id=pec.GSM8K_REPO,
            repo_type="dataset",
            revision=pec.GSM8K_REV,
            filename=pec.GSM8K_TEST_PARQUET,
            cache_dir=str(cache_dir),
            token=token,
        )
    )
    math500_path = Path(
        hf_hub_download(
            repo_id=pec.MATH500_REPO,
            repo_type="dataset",
            revision=pec.MATH500_REV,
            filename=pec.MATH500_FILE,
            cache_dir=str(cache_dir),
            token=token,
        )
    )

    out = {
        "model_dir": model_dir,
        "train_parquet": train_pq,
        "test_parquet": test_pq,
        "math500_jsonl": math500_path,
    }
    if download_lenses:
        lens_dir.mkdir(parents=True, exist_ok=True)
        for key, rel in (("jlens", pec.LLAMA31_JLENS_FILE), ("rlens", pec.LLAMA31_RLENS_FILE)):
            lp = Path(
                hf_hub_download(
                    repo_id=pec.NEURONPEDIA_LENS_REPO,
                    repo_type="model",
                    filename=rel,
                    local_dir=str(lens_dir),
                    cache_dir=str(cache_dir),
                    token=token,
                )
            )
            out[key] = lp
    return out


def _generate_k2_rollouts_vllm(
    *,
    model_dir: Path,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    indices: list[int],
    split_name: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    gpu_memory_utilization: float,
    llm_engine: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    from vllm import LLM, SamplingParams

    if llm_engine is None:
        llm_engine = LLM(
            model=str(model_dir),
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=float(gpu_memory_utilization),
            max_model_len=2048,
            seed=int(seed),
            enforce_eager=False,
        )

    prompt_strs = [
        pec.render_llama3_prompt(tokenizer, pec.GSM8K_USER_TEMPLATE.format(question=rows[idx]["question"]))
        for idx in indices
    ]
    prompt_inputs = pec.build_vllm_prompt_inputs(tokenizer, prompt_strs)
    sp = SamplingParams(
        n=2,
        temperature=float(temperature),
        top_p=float(top_p),
        max_tokens=int(max_tokens),
        stop_token_ids=list(pec.LLAMA3_STOP_IDS),
        seed=int(seed),
    )
    t0 = time.time()
    outputs = llm_engine.generate(prompt_inputs, sp)
    pec.assert_vllm_output_single_bos(outputs)
    wall = time.time() - t0
    print(f"[k=2 rollouts:{split_name}] Generated {len(outputs)}×2 completions in {wall:.1f}s", flush=True)

    raw_rows: list[dict[str, Any]] = []
    tokenized_rows: list[dict[str, Any]] = []
    for idx, out in zip(indices, outputs):
        row = rows[idx]
        cands = []
        for comp in out.outputs:
            tids = list(comp.token_ids)
            capped = (len(tids) >= max_tokens) and (str(comp.finish_reason) == "length")
            cands.append({
                "text": str(comp.text),
                "tokens": len(tids),
                "finish_reason": str(comp.finish_reason),
                "capped": bool(capped),
            })
        picked = pec.select_k2_first_correct(cands, gold=row["answer"])
        raw_rows.append({
            "id": f"gsm8k:{split_name}:{idx}",
            "source_index": int(idx),
            "question": row["question"],
            "gold": row["answer"],
            "candidates": cands,
            "selected_index": picked["selected_index"] if picked is not None else None,
        })
        if picked is not None:
            tok_item = pec.tokenize_llama3_sft_item(
                tokenizer,
                question=row["question"],
                target=picked["text"],
                item_id=f"gsm8k:{split_name}:{idx}",
                source_index=int(idx),
                gold=row["answer"],
            )
            tok_item["k2_selected_index"] = int(picked["selected_index"])
            tok_item["k2_tm_rule"] = str(picked["tm_rule"])
            tokenized_rows.append(tok_item)

    return raw_rows, tokenized_rows, llm_engine


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Stage 1: Deterministic GSM8K 7000/473 data prep + k=2 rollouts")
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--lens-dir", type=Path, default=Path("/root/lenses"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/root/.hf_cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--mirror-dir", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e/data"))
    ap.add_argument("--n-train", type=int, default=7000)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--skip-k2-rollouts", action="store_true")
    ap.add_argument("--skip-lens-download", action="store_true")
    ap.add_argument("--k2-temp", type=float, default=0.7)
    ap.add_argument("--k2-top-p", type=float, default=0.95)
    ap.add_argument("--k2-max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.time()
    token = pec.resolve_hf_token()
    assets = _download_pinned_assets(
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        token=token,
        download_lenses=not args.skip_lens_download,
        lens_dir=args.lens_dir,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(assets["model_dir"]), local_files_only=True)
    tmpl_sha = pec.verify_prompt_template_sha256(tokenizer)
    print(f"[preflight] Tokenizer verified OK (prompt_template_sha256={tmpl_sha[:12]}...)", flush=True)

    train_rows = _read_parquet_rows(assets["train_parquet"])
    test_rows = _read_parquet_rows(assets["test_parquet"])
    assert len(train_rows) == 7473, f"Expected 7473 GSM8K train rows, got {len(train_rows)}"
    assert len(test_rows) == 1319, f"Expected 1319 GSM8K test rows, got {len(test_rows)}"
    pec.assert_no_question_overlap([r["question"] for r in train_rows], [r["question"] for r in test_rows])

    train_idx, val_idx = pec.build_gsm8k_train_val_split(len(train_rows), n_train=args.n_train, seed=args.split_seed)
    print(f"[split] GSM8K train={len(train_idx)} / val={len(val_idx)} / test={len(test_rows)} (0 overlap)", flush=True)

    identity_payload = {
        "stage": "phase_e_prepare_data_v2_single_bos",
        "model_rev": pec.LLAMA31_8B_REV,
        "gsm8k_rev": pec.GSM8K_REV,
        "math500_rev": pec.MATH500_REV,
        "prompt_template_sha256": tmpl_sha,
        "n_train": int(args.n_train),
        "split_seed": int(args.split_seed),
        "include_k2": not args.skip_k2_rollouts,
        "k2_temp": float(args.k2_temp),
        "k2_top_p": float(args.k2_top_p),
        "k2_max_tokens": int(args.k2_max_tokens),
    }
    id_sha = pec.compute_identity_sha256(identity_payload)
    if pec.restore_from_mirror_if_needed(args.out_dir, args.mirror_dir, expected_identity_sha256=id_sha):
        print(f"[SKIP] Data prep already complete & verified (id={id_sha[:12]}...)", flush=True)
        if args.upload_hf:
            pec.upload_folder_to_hf(args.out_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/data")
        return 0

    pec.invalidate_unit_completion(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gold train & val tokenized JSONLs
    gold_train = [
        pec.tokenize_llama3_sft_item(
            tokenizer,
            question=train_rows[i]["question"],
            target=train_rows[i]["answer"],
            item_id=f"gsm8k:train:{i}",
            source_index=i,
            gold=train_rows[i]["answer"],
        )
        for i in train_idx
    ]
    gold_val = [
        pec.tokenize_llama3_sft_item(
            tokenizer,
            question=train_rows[i]["question"],
            target=train_rows[i]["answer"],
            item_id=f"gsm8k:val:{i}",
            source_index=i,
            gold=train_rows[i]["answer"],
        )
        for i in val_idx
    ]
    test_items = []
    for i, r in enumerate(test_rows):
        p_str = pec.render_llama3_prompt(tokenizer, pec.GSM8K_USER_TEMPLATE.format(question=r["question"]))
        test_items.append({
            "id": f"gsm8k:test:{i}",
            "source_index": i,
            "question": r["question"],
            "gold": r["answer"],
            "prompt": p_str,
            "prompt_ids": pec.encode_llama3_prompt_ids(tokenizer, p_str),
        })
    math500_raw = [json.loads(line) for line in assets["math500_jsonl"].read_text(encoding="utf-8").splitlines() if line.strip()]
    math500_items = []
    for i, r in enumerate(math500_raw):
        p_str = pec.render_llama3_prompt(tokenizer, pec.MATH500_USER_TEMPLATE.format(problem=r["problem"]))
        math500_items.append({
            "id": f"math500:{i}",
            "source_index": i,
            "problem": r["problem"],
            "answer": r["answer"],
            "level": int(r.get("level", 0)),
            "subject": str(r.get("subject", "")),
            "prompt": p_str,
            "prompt_ids": pec.encode_llama3_prompt_ids(tokenizer, p_str),
        })

    pdc.write_jsonl_atomic(args.out_dir / "gold_train.jsonl", gold_train)
    pdc.write_jsonl_atomic(args.out_dir / "gold_val.jsonl", gold_val)
    pdc.write_jsonl_atomic(args.out_dir / "gsm8k_test1319.jsonl", test_items)
    pdc.write_jsonl_atomic(args.out_dir / "math500_test.jsonl", math500_items)
    print(
        f"[gold] Tokenized train={len(gold_train)} (max_len={max(len(x['input_ids']) for x in gold_train)}), "
        f"val={len(gold_val)} (max_len={max(len(x['input_ids']) for x in gold_val)})",
        flush=True,
    )

    k2_stats: dict[str, Any] = {"skipped": bool(args.skip_k2_rollouts)}
    if not args.skip_k2_rollouts:
        raw_tr, k2_train, llm = _generate_k2_rollouts_vllm(
            model_dir=assets["model_dir"],
            tokenizer=tokenizer,
            rows=train_rows,
            indices=train_idx,
            split_name="train",
            temperature=args.k2_temp,
            top_p=args.k2_top_p,
            max_tokens=args.k2_max_tokens,
            seed=args.split_seed,
            gpu_memory_utilization=args.gpu_memory_utilization,
            llm_engine=None,
        )
        raw_va, k2_val, llm = _generate_k2_rollouts_vllm(
            model_dir=assets["model_dir"],
            tokenizer=tokenizer,
            rows=train_rows,
            indices=val_idx,
            split_name="val",
            temperature=args.k2_temp,
            top_p=args.k2_top_p,
            max_tokens=args.k2_max_tokens,
            seed=args.split_seed + 1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            llm_engine=llm,
        )
        del llm
        pdc.write_jsonl_atomic(args.out_dir / "k2_raw_rollouts_train.jsonl", raw_tr)
        pdc.write_jsonl_atomic(args.out_dir / "k2_raw_rollouts_val.jsonl", raw_va)
        pdc.write_jsonl_atomic(args.out_dir / "k2_train.jsonl", k2_train)
        pdc.write_jsonl_atomic(args.out_dir / "k2_val.jsonl", k2_val)
        if len(k2_train) < 5500:
            raise AssertionError(f"k=2 train yield too low: {len(k2_train)} < 5500 (raw rollouts saved to {args.out_dir})")
        if len(k2_val) < 370:
            raise AssertionError(f"k=2 val yield too low: {len(k2_val)} < 370 (raw rollouts saved to {args.out_dir})")
        k2_stats = {
            "skipped": False,
            "train_yield": len(k2_train),
            "train_yield_pct": round(100.0 * len(k2_train) / len(train_idx), 2),
            "val_yield": len(k2_val),
            "val_yield_pct": round(100.0 * len(k2_val) / len(val_idx), 2),
            "train_max_len": max(len(x["input_ids"]) for x in k2_train),
            "val_max_len": max(len(x["input_ids"]) for x in k2_val),
            "train_mean_completion_tokens": round(
                sum(x["completion_tokens"] for x in k2_train) / len(k2_train), 2
            ),
        }
        print(
            f"[k=2] Filtered train={k2_stats['train_yield']}/{len(train_idx)} ({k2_stats['train_yield_pct']}%), "
            f"val={k2_stats['val_yield']}/{len(val_idx)} ({k2_stats['val_yield_pct']}%), "
            f"mean_comp_tok={k2_stats['train_mean_completion_tokens']}",
            flush=True,
        )

    file_hashes = {}
    for fname in (
        "gold_train.jsonl",
        "gold_val.jsonl",
        "gsm8k_test1319.jsonl",
        "math500_test.jsonl",
        "k2_train.jsonl",
        "k2_val.jsonl",
    ):
        fp = args.out_dir / fname
        if fp.exists():
            file_hashes[fname] = pec.file_sha256(fp)

    manifest = {
        "identity_sha256": id_sha,
        "config": identity_payload,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "gold": {
            "n_train": len(gold_train),
            "n_val": len(gold_val),
            "train_mean_completion_tokens": round(
                sum(x["completion_tokens"] for x in gold_train) / len(gold_train), 2
            ),
        },
        "k2": k2_stats,
        "file_sha256": file_hashes,
        "wall_sec": round(time.time() - t_start, 2),
    }
    pdc.write_json_atomic(args.out_dir / "data_manifest.json", manifest)
    pdc.write_json_atomic(args.out_dir / "config.json", identity_payload)
    pec.mark_unit_complete(args.out_dir, identity_sha256=id_sha, payload={"file_sha256": file_hashes})

    if args.mirror_dir:
        n_copied = pec.mirror_dir_bytes(args.out_dir, args.mirror_dir)
        print(f"[mirror] Copied {n_copied} files -> {args.mirror_dir}", flush=True)
    if args.upload_hf:
        pec.upload_folder_to_hf(args.out_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/data")

    print(f"[DONE] Phase E Stage 1 finished in {manifest['wall_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
