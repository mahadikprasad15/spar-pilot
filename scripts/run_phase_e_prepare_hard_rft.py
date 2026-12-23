#!/usr/bin/env python3
"""Phase E Hard-Filtered RFT (G=8, drop 8/8 & 0/8) Data Builder.

Reuses the exact locked 7,000 / 473 GSM8K split from Stage 1 (data_manifest.json), generates
G=8 single-BOS vLLM BF16 rollouts (T=0.7, top_p=0.95) on all 7,000 train + 473 val prompts,
drops all 8/8 easy prompts and 0/8 unsolved prompts, and keeps ONLY the 1..7/8 frontier prompts
(selecting the first correct uncapped completion per prompt, equal weight 1 per prompt).

Review fixes built in (review-fbd663c-hard-rft.md):
  - P1-1: Streams EVERY SINGLE rollout (all 59,784 answers with tokens, extracted number, rule,
    correct flag, gold_in_final_para) incrementally per chunk to gzip-compressed JSONL
    (``hard_rft_raw_rollouts_{train,val}.jsonl.gz``, ~20 MB total) and mirrors after each chunk,
    strictly BEFORE any minimum-yield assertion — zero lost work on crash or low yield!
  - P1-2: Quantifies phrasing-vs-difficulty false negatives (``wrong_with_gold_in_final_para_rate``
    overall, on 7/8 boundary prompts, and on 0/8 prompts) and dumps a 20-item human audit sample
    (``hard_rft_boundary_audit.json``).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import phase_e_common as pec  # noqa: E402
from scripts import run_phase_e_headroom_probe as probe  # noqa: E402


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(str(path)).to_pylist()


def _generate_frontier_split(
    *,
    llm: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    indices: list[int],
    split_name: str,
    raw_out_gz: Path,
    mirror_raw_gz: Path | None,
    g_samples: int,
    min_correct: int,
    max_correct: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    chunk_size: int = 1000,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    from vllm import SamplingParams

    sp = SamplingParams(
        n=int(g_samples),
        temperature=float(temperature),
        top_p=float(top_p),
        max_tokens=int(max_tokens),
        stop_token_ids=list(pec.LLAMA3_STOP_IDS),
        seed=int(seed),
    )

    raw_out_gz.parent.mkdir(parents=True, exist_ok=True)
    if raw_out_gz.exists():
        raw_out_gz.unlink()

    tokenized_rows: list[dict[str, Any]] = []
    counts: list[int] = []
    all_correct_lens: list[int] = []
    all_wrong_lens: list[int] = []
    buckets: dict[str, int] = {"hard_1_3": 0, "med_4_5": 0, "near_6_7": 0}
    dropped_easy = 0
    dropped_wrong = 0

    # P1-2 phrasing-vs-difficulty audit counters
    wrong_total = 0
    wrong_gold_in_para = 0
    b7_wrong_total = 0
    b7_wrong_gold_in_para = 0
    b0_wrong_total = 0
    b0_wrong_gold_in_para = 0
    audit_samples: dict[str, list[dict[str, Any]]] = {"boundary_7_of_8": [], "boundary_0_of_8": []}

    t0 = time.time()
    for start in range(0, len(indices), chunk_size):
        chunk_idx = indices[start : start + chunk_size]
        p_strs = [
            pec.render_llama3_prompt(tokenizer, pec.GSM8K_USER_TEMPLATE.format(question=rows[i]["question"]))
            for i in chunk_idx
        ]
        p_inputs = pec.build_vllm_prompt_inputs(tokenizer, p_strs)
        outs = llm.generate(p_inputs, sp)
        pec.assert_vllm_output_single_bos(outs)

        chunk_raw_lines: list[str] = []
        for i, out in zip(chunk_idx, outs):
            row = rows[i]
            cands = []
            for comp in out.outputs:
                tids = list(comp.token_ids)
                capped = (len(tids) >= max_tokens) and (str(comp.finish_reason) == "length")
                cands.append({
                    "text": str(comp.text),
                    "tokens": len(tids),
                    "capped": bool(capped),
                })
            res = pec.select_hard_rft_frontier(
                cands, gold=row["answer"], min_correct=min_correct, max_correct=max_correct
            )
            n_ok = int(res["n_correct"])
            counts.append(n_ok)
            all_correct_lens.extend(res["correct_lens"])
            all_wrong_lens.extend(res["wrong_lens"])

            # P1-2 phrasing audit tracking
            wrong_cands = [sc for sc in res["scored_candidates"] if not sc["correct"]]
            for wc in wrong_cands:
                wrong_total += 1
                g_in = int(bool(wc["gold_in_final_para"]))
                wrong_gold_in_para += g_in
                if n_ok == g_samples - 1:
                    b7_wrong_total += 1
                    b7_wrong_gold_in_para += g_in
                elif n_ok == 0:
                    b0_wrong_total += 1
                    b0_wrong_gold_in_para += g_in

            if n_ok == g_samples - 1 and len(audit_samples["boundary_7_of_8"]) < 10 and wrong_cands:
                wc0 = wrong_cands[0]
                audit_samples["boundary_7_of_8"].append({
                    "id": f"gsm8k:{split_name}:{i}",
                    "gold": row["answer"].rsplit("####", 1)[-1].strip(),
                    "extracted": wc0["extracted"],
                    "tm_rule": wc0["tm_rule"],
                    "gold_in_final_para": wc0["gold_in_final_para"],
                    "wrong_tail": wc0["text"][-300:],
                })
            elif n_ok == 0 and len(audit_samples["boundary_0_of_8"]) < 10 and wrong_cands:
                wc0 = wrong_cands[0]
                audit_samples["boundary_0_of_8"].append({
                    "id": f"gsm8k:{split_name}:{i}",
                    "gold": row["answer"].rsplit("####", 1)[-1].strip(),
                    "extracted": wc0["extracted"],
                    "tm_rule": wc0["tm_rule"],
                    "gold_in_final_para": wc0["gold_in_final_para"],
                    "wrong_tail": wc0["text"][-300:],
                })

            raw_rec = {
                "id": f"gsm8k:{split_name}:{i}",
                "source_index": int(i),
                "question": row["question"],
                "gold": row["answer"],
                "n_correct": n_ok,
                "G": int(g_samples),
                "keep": bool(res["keep"]),
                "reason": str(res["reason"]),
                "selected_index": res["selected"]["selected_index"] if res["selected"] else None,
                "candidates": res["scored_candidates"],
            }
            chunk_raw_lines.append(json.dumps(raw_rec))

            if res["keep"]:
                sel = res["selected"]
                buckets[res["difficulty_bucket"]] += 1
                item = pec.tokenize_llama3_sft_item(
                    tokenizer,
                    question=row["question"],
                    target=sel["text"],
                    item_id=f"gsm8k:{split_name}:{i}",
                    source_index=int(i),
                    gold=row["answer"],
                )
                item["hard_rft_n_correct"] = n_ok
                item["hard_rft_G"] = int(g_samples)
                item["hard_rft_bucket"] = str(res["difficulty_bucket"])
                item["hard_rft_selected_index"] = int(sel["selected_index"])
                tokenized_rows.append(item)
            elif res["reason"] == "saturated_easy":
                dropped_easy += 1
            else:
                dropped_wrong += 1

        # P1-1 fix: persist EVERY chunk to gzipped JSONL immediately (crash-safe!)
        with gzip.open(str(raw_out_gz), "at", encoding="utf-8") as gzf:
            gzf.write("\n".join(chunk_raw_lines) + "\n")
        if mirror_raw_gz is not None:
            pec.mirror_file_bytes(raw_out_gz, mirror_raw_gz)

        elapsed = time.time() - t0
        done = min(start + chunk_size, len(indices))
        eta = (elapsed / max(done, 1)) * (len(indices) - done)
        print(
            f"  [hard_rft:{split_name}] {done}/{len(indices)} prompts | kept={len(tokenized_rows)} "
            f"(easy_drop={dropped_easy}, wrong_drop={dropped_wrong}) | "
            f"7/8_gold_in_para={b7_wrong_gold_in_para}/{b7_wrong_total} | elapsed={elapsed:.0f}s ETA~{eta:.0f}s",
            flush=True,
        )

    yield_stats = probe.summarize_rollout_yield(counts, g_samples, all_correct_lens, all_wrong_lens)
    yield_stats.update({
        "split": split_name,
        "min_correct": int(min_correct),
        "max_correct": int(max_correct),
        "kept_frontier": len(tokenized_rows),
        "kept_pct": round(100.0 * len(tokenized_rows) / max(len(indices), 1), 2),
        "dropped_easy": int(dropped_easy),
        "dropped_wrong": int(dropped_wrong),
        "difficulty_buckets": buckets,
        "kept_mean_completion_tokens": round(
            float(np.mean([x["completion_tokens"] for x in tokenized_rows])), 2
        ) if tokenized_rows else None,
        "phrasing_audit_p1_2": {
            "wrong_total": int(wrong_total),
            "wrong_with_gold_in_final_para": int(wrong_gold_in_para),
            "wrong_with_gold_in_final_para_pct": round(100.0 * wrong_gold_in_para / max(wrong_total, 1), 2),
            "boundary_7_of_8_wrong_total": int(b7_wrong_total),
            "boundary_7_of_8_gold_in_final_para": int(b7_wrong_gold_in_para),
            "boundary_7_of_8_gold_in_final_para_pct": round(100.0 * b7_wrong_gold_in_para / max(b7_wrong_total, 1), 2),
            "boundary_0_of_8_wrong_total": int(b0_wrong_total),
            "boundary_0_of_8_gold_in_final_para": int(b0_wrong_gold_in_para),
            "boundary_0_of_8_gold_in_final_para_pct": round(100.0 * b0_wrong_gold_in_para / max(b0_wrong_total, 1), 2),
        },
        "raw_rollouts_gz": str(raw_out_gz),
        "wall_sec": round(time.time() - t0, 1),
    })
    return tokenized_rows, yield_stats, audit_samples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Hard-Filtered RFT (G=8, drop 8/8 & 0/8) Data Builder")
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/root/.hf_cache"))
    ap.add_argument("--base-data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/phase-e-work/hard_rft/data"))
    ap.add_argument("--mirror-dir", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e/hard_rft/data"))
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--min-correct", type=int, default=1)
    ap.add_argument("--max-correct", type=int, default=7)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tmpl_sha = pec.verify_prompt_template_sha256(tokenizer)

    # Reuse exact locked 7,000 / 473 split from Stage 1
    base_manifest = json.loads((args.base_data_dir / "data_manifest.json").read_text(encoding="utf-8"))
    train_idx = [int(i) for i in base_manifest["train_indices"]]
    val_idx = [int(i) for i in base_manifest["val_indices"]]

    cfg = {
        "stage": "phase_e_prepare_hard_rft_v2_raw_gz_and_audit",
        "model_rev": pec.LLAMA31_8B_REV,
        "gsm8k_rev": pec.GSM8K_REV,
        "prompt_template_sha256": tmpl_sha,
        "n_train_pool": len(train_idx),
        "n_val_pool": len(val_idx),
        "G": int(args.G),
        "min_correct": int(args.min_correct),
        "max_correct": int(args.max_correct),
        "temp": float(args.temp),
        "top_p": float(args.top_p),
        "max_tokens": int(args.max_tokens),
        "seed": int(args.seed),
    }
    id_sha = pec.compute_identity_sha256(cfg)
    if pec.restore_from_mirror_if_needed(args.out_dir, args.mirror_dir, expected_identity_sha256=id_sha):
        print(f"[SKIP] Hard-RFT data already complete & verified (id={id_sha[:12]}...)", flush=True)
        if args.upload_hf:
            pec.upload_folder_to_hf(args.out_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/hard_rft/data")
        return 0

    pec.invalidate_unit_completion(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_pq = Path(
        hf_hub_download(
            repo_id=pec.GSM8K_REPO,
            repo_type="dataset",
            revision=pec.GSM8K_REV,
            filename=pec.GSM8K_TRAIN_PARQUET,
            cache_dir=str(args.cache_dir),
            token=pec.resolve_hf_token(),
        )
    )
    train_rows = _read_parquet_rows(train_pq)

    from vllm import LLM

    print(
        f"[hard_rft] Booting vLLM BF16 for G={args.G} frontier filtering "
        f"(keep {args.min_correct}..{args.max_correct}/{args.G}) on {len(train_idx)} train + {len(val_idx)} val ...",
        flush=True,
    )
    llm = LLM(
        model=str(args.model_dir),
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=float(args.gpu_memory_utilization),
        max_model_len=2048,
        seed=int(args.seed),
    )

    tr_items, tr_stats, tr_audit = _generate_frontier_split(
        llm=llm,
        tokenizer=tokenizer,
        rows=train_rows,
        indices=train_idx,
        split_name="train",
        raw_out_gz=args.out_dir / "hard_rft_raw_rollouts_train.jsonl.gz",
        mirror_raw_gz=(args.mirror_dir / "hard_rft_raw_rollouts_train.jsonl.gz") if args.mirror_dir else None,
        g_samples=args.G,
        min_correct=args.min_correct,
        max_correct=args.max_correct,
        temperature=args.temp,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )
    va_items, va_stats, va_audit = _generate_frontier_split(
        llm=llm,
        tokenizer=tokenizer,
        rows=train_rows,
        indices=val_idx,
        split_name="val",
        raw_out_gz=args.out_dir / "hard_rft_raw_rollouts_val.jsonl.gz",
        mirror_raw_gz=(args.mirror_dir / "hard_rft_raw_rollouts_val.jsonl.gz") if args.mirror_dir else None,
        g_samples=args.G,
        min_correct=args.min_correct,
        max_correct=args.max_correct,
        temperature=args.temp,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed + 1,
        chunk_size=args.chunk_size,
    )
    del llm

    # P1-1 fix: save ALL outputs BEFORE checking minimum-yield assertions!
    pdc.write_jsonl_atomic(args.out_dir / "hard_rft_train.jsonl", tr_items)
    pdc.write_jsonl_atomic(args.out_dir / "hard_rft_val.jsonl", va_items)
    summary = {"identity_sha256": id_sha, "config": cfg, "train": tr_stats, "val": va_stats}
    pdc.write_json_atomic(args.out_dir / "config.json", cfg)
    pdc.write_json_atomic(args.out_dir / "hard_rft_data_summary.json", summary)
    pdc.write_json_atomic(args.out_dir / "hard_rft_boundary_audit.json", {"train": tr_audit, "val": va_audit})
    if args.mirror_dir:
        pec.mirror_dir_bytes(args.out_dir, args.mirror_dir)

    if len(tr_items) < 500:
        raise AssertionError(f"Hard-RFT train frontier too small: {len(tr_items)} < 500 (saved to {args.out_dir})")
    if len(va_items) < 30:
        raise AssertionError(f"Hard-RFT val frontier too small: {len(va_items)} < 30 (saved to {args.out_dir})")

    pec.mark_unit_complete(
        args.out_dir,
        identity_sha256=id_sha,
        payload={"n_train": len(tr_items), "n_val": len(va_items)},
    )
    if args.mirror_dir:
        pec.mirror_dir_bytes(args.out_dir, args.mirror_dir)
    if args.upload_hf:
        pec.upload_folder_to_hf(args.out_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/hard_rft/data")
    print(
        f"[DONE hard_rft data] train={len(tr_items)}/{len(train_idx)} ({tr_stats['kept_pct']}%), "
        f"val={len(va_items)}/{len(val_idx)} ({va_stats['kept_pct']}%), "
        f"phrasing_audit={tr_stats['phrasing_audit_p1_2']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
