"""Phase D Stage 1: Per-Token CE / KL Objective Recovery Decomposition.

Runs pure forward passes in strict IEEE FP32 on ``val128`` to answer:
  1. Gold SFT (s42, s43, + s43 4-syntax-writers ablated): Where does sparse CE recovery come
     from across View A (coarse 3), View B (fine 6), digit roles (post_equals vs copy vs other),
     and 1st-vs-repeat occurrence of ``<<`` / ``\\``?
  2. Self-Distilled SFT k=2 (s42, s43): Exact same decomposition on ``val128-k2`` targets.
  3. Offline GRPO (distill-r2, 4 binary mid-layer neurons): Exact full-vocab per-token Forward KL
     ``D_KL(P_DenseOffGRPO || P_M)`` on the shared untuned-base ``val128`` token stream.

Usage on A100 Pod (with sl-0 mounted at /workspace):
  python scripts/run_phase_d_ce_decomp.py \\
    --model-dir /workspace/neuron-audit/inputs/models/989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \\
    --artifacts-root /workspace/neuron-audit/c-attribution \\
    --out-dir /workspace/neuron-audit/c-attribution/phase-d/stage1_ce_decomp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import rewire_module as rm  # noqa: E402
from scripts import run_phase_b_causal_suite as pb  # noqa: E402

DEFAULT_DISTILL_R2_CKPT = (
    "/workspace/neuron-audit/c-attribution/"
    "sparse-rewiring-production-offgrpo-phase-c-distill-r2-sparse-offgrpo-distill-r1-s42/"
    "c-attribution/sparse-rewiring/arms/sparse-offgrpo-distill-r1-s42/checkpoints/checkpoint-320"
)
DEFAULT_SHARED_BASE_STREAM = (
    "/workspace/neuron-audit/c-attribution/phase-b-causal-suite/shared_base_val128_stream.json"
)
GOLD_S43_SYNTAX_WRITERS: list[tuple[int, int]] = [(25, 734), (25, 7470), (27, 1866), (27, 3855)]

LOGGED_DENSE_CE_GAIN: dict[str, float] = {
    "gold": 0.1777,   # Untuned 0.5728 - Dense Gold 0.3951
    "k2": 0.0457,     # Untuned 0.3117 - Dense k=2 0.2660
}
LOGGED_GRPO_KL_RECOVERY: float = 0.526


def build_default_config(model_dir: str, artifacts_root: str) -> dict[str, Any]:
    root = artifacts_root.rstrip("/")
    cfg = json.loads(json.dumps(pb.DEFAULT_PATHS))
    cfg["model_dir"] = model_dir
    cfg["distill_r2_ckpt"] = DEFAULT_DISTILL_R2_CKPT
    cfg["shared_base_stream"] = DEFAULT_SHARED_BASE_STREAM
    # Rewrite default paths only if a custom artifacts_root was passed
    if root != "/workspace/neuron-audit/c-attribution":
        cfg["val128_gold_items"] = cfg["val128_gold_items"].replace("/workspace/neuron-audit/c-attribution", root)
        cfg["val128_k2_targets"] = cfg["val128_k2_targets"].replace("/workspace/neuron-audit/c-attribution", root)
        cfg["distill_r2_ckpt"] = cfg["distill_r2_ckpt"].replace("/workspace/neuron-audit/c-attribution", root)
        cfg["shared_base_stream"] = cfg["shared_base_stream"].replace("/workspace/neuron-audit/c-attribution", root)
        for k in cfg["sparse_arms"]:
            cfg["sparse_arms"][k]["ckpt_dir"] = cfg["sparse_arms"][k]["ckpt_dir"].replace(
                "/workspace/neuron-audit/c-attribution", root
            )
    return cfg


def _response_slice_and_tags(
    item: Mapping[str, Any],
    tokenizer: Any,
    special_ids: set[int],
) -> tuple[list[int], int, list[int], list[dict[str, Any]]]:
    """Return (full_input_ids, first_sup_pos, resp_token_ids, token_tags)."""
    input_ids = [int(x) for x in item["input_ids"]]
    labels = [int(x) for x in item["labels"]]
    # Supervised response positions in shifted CE: target is labels[pos] predicted by logits[pos-1]
    sup_positions = [i for i, v in enumerate(labels) if v != -100 and i >= 1]
    if not sup_positions:
        raise ValueError(f"item {item.get('id')} has no supervised response tokens")
    resp_ids = [labels[i] for i in sup_positions]
    tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in resp_ids]
    tags = pdc.classify_response_tokens(resp_ids, tok_strs, special_ids=special_ids)
    return input_ids, sup_positions[0], resp_ids, tags


@torch.no_grad()
def compute_per_token_nll(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> list[np.ndarray]:
    """Compute exact FP32 per-token negative log-likelihood for each item's supervised response tokens."""
    model.eval()
    per_prob: list[np.ndarray] = []
    for it in items:
        input_ids = [int(x) for x in it["input_ids"]]
        labels = [int(x) for x in it["labels"]]
        sup_pos = [i for i, v in enumerate(labels) if v != -100 and i >= 1]
        inp = torch.tensor([input_ids], dtype=torch.long, device=device)
        logits = model(input_ids=inp, use_cache=False).logits[0].float()  # [seq, vocab]
        pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)
        tgt_ids = torch.tensor([labels[i] for i in sup_pos], dtype=torch.long, device=device)
        sel_logits = logits.index_select(0, pred_pos)  # [T_resp, vocab]
        nll = F.cross_entropy(sel_logits, tgt_ids, reduction="none")
        if not torch.isfinite(nll).all():
            raise ValueError(f"non-finite NLL on item {it.get('id')}")
        per_prob.append(nll.detach().cpu().numpy().astype(np.float64))
    return per_prob


@torch.no_grad()
def compute_per_token_teacher_logprobs(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    batch_chunk_tokens: int = 128,
) -> list[np.ndarray]:
    """Compute exact full-vocab FP32 log-probs for Dense Offline-GRPO teacher (CPU-offloaded per item)."""
    model.eval()
    # To avoid storing huge [28k, 151k] float32 (~17 GB) in RAM, return KL directly via paired pass below.
    raise NotImplementedError("Use compute_paired_forward_kl_per_token to avoid storing 17 GB logits")


@torch.no_grad()
def compute_paired_forward_kl_per_token(
    model: torch.nn.Module,
    teacher_adapter_dir: str | Path,
    sparse_ckpt_dir: str | Path,
    items: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute exact full-vocab FP32 Forward KL ``D_KL(P_D || P_B)`` and ``D_KL(P_D || P_S)`` item-by-item.

    Keeps peak extra memory to a single sequence's logits (~150 MB), zero kl_k3 approximations.
    """
    model.eval()
    kl_base_list: list[np.ndarray] = []
    kl_sparse_list: list[np.ndarray] = []

    # Load sparse checkpoint once
    pb.load_sparse_rewire_state(model, sparse_ckpt_dir)

    for it in items:
        input_ids = [int(x) for x in it["input_ids"]]
        labels = [int(x) for x in it["labels"]]
        sup_pos = [i for i, v in enumerate(labels) if v != -100 and i >= 1]
        inp = torch.tensor([input_ids], dtype=torch.long, device=device)
        pred_pos = torch.tensor([i - 1 for i in sup_pos], dtype=torch.long, device=device)

        # 1. Teacher (Dense Offline-GRPO overlay; rewire automatically OFF inside dense_lora_overlay)
        with pb.dense_lora_overlay(model, teacher_adapter_dir):
            t_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
            lp_d = F.log_softmax(t_logits.double(), dim=-1)
            p_d = lp_d.exp()
            del t_logits

        # 2. Untuned Base (rewire OFF) — exact FP64 Forward KL (no FP32 cancellation, no clamp)
        with rm.off(model):
            b_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
            kl_b = (p_d * (lp_d - F.log_softmax(b_logits.double(), dim=-1))).sum(dim=-1)
            del b_logits

        # 3. Sparse distill-r2 (rewire ON, deterministic binary gates) — exact FP64 Forward KL
        s_logits = model(input_ids=inp, use_cache=False).logits[0].float().index_select(0, pred_pos)
        kl_s = (p_d * (lp_d - F.log_softmax(s_logits.double(), dim=-1))).sum(dim=-1)
        del s_logits, p_d, lp_d

        kb = kl_b.detach().cpu().numpy().astype(np.float64)
        ks = kl_s.detach().cpu().numpy().astype(np.float64)
        if not (np.all(np.isfinite(kb)) and np.all(np.isfinite(ks))):
            raise ValueError(f"non-finite Forward KL on item {it.get('id')}")
        if float(kb.min()) < -1e-7:
            raise AssertionError(
                f"spec §2.2 Forward-KL invariant failed: min kl_base={float(kb.min()):.3e} < -1e-7 on {it.get('id')}"
            )
        if float(ks.min()) < -1e-7:
            raise AssertionError(
                f"spec §2.2 Forward-KL invariant failed: min kl_sparse={float(ks.min()):.3e} < -1e-7 on {it.get('id')}"
            )
        kl_base_list.append(kb)
        kl_sparse_list.append(ks)

    return kl_base_list, kl_sparse_list


def _save_npz(out_path: Path, problems: Sequence[Mapping[str, Any]]) -> None:
    coarse_map = {c: i for i, c in enumerate(pdc.COARSE_CATEGORIES)}
    fine_map = {c: i for i, c in enumerate(pdc.FINE_CATEGORIES)}
    g_d, g_s, c_id, f_id, p_id = [], [], [], [], []
    for pi, prob in enumerate(problems):
        gd = np.asarray(prob["g_dense"], dtype=np.float32)
        gs = np.asarray(prob["g_sparse"], dtype=np.float32)
        g_d.append(gd)
        g_s.append(gs)
        c_id.append(np.array([coarse_map[t["coarse"]] for t in prob["tags"]], dtype=np.int16))
        f_id.append(np.array([fine_map[t["fine"]] for t in prob["tags"]], dtype=np.int16))
        p_id.append(np.full(gd.shape[0], pi, dtype=np.int32))
    np.savez_compressed(
        out_path,
        g_dense=np.concatenate(g_d),
        g_sparse=np.concatenate(g_s),
        coarse_id=np.concatenate(c_id),
        fine_id=np.concatenate(f_id),
        prob_id=np.concatenate(p_id),
        coarse_names=np.array(pdc.COARSE_CATEGORIES),
        fine_names=np.array(pdc.FINE_CATEGORIES),
    )


def _print_summary_table(label: str, decomp: Mapping[str, Any], view: str = "fine") -> None:
    blk = decomp[view]
    print(f"\n=== {label} [{view}] | total_dense={blk['delta_total_dense']:.4f} | total_sparse={blk['delta_total_sparse']:.4f} | overall_rec={blk['overall_recovery']} ===")
    print(f"{'Category':24s} | {'Tok':>6s} | {'Δ_dense':>8s} | {'Share':>6s} | {'Δ_sparse':>8s} | {'Rec':>7s}")
    for cat, row in blk["categories"].items():
        sh = f"{100 * row['share_dense']:5.1f}%" if row["share_dense"] is not None else "  n/a "
        rc = f"{100 * row['recovery']:6.1f}%" if row["recovery"] is not None else "  supp "
        print(f"{cat:24s} | {row['n_tokens']:6d} | {row['delta_contrib_dense']:8.4f} | {sh} | {row['delta_contrib_sparse']:8.4f} | {rc}")


def run_ce_decomp(
    cfg: Mapping[str, Any],
    out_dir: Path,
    *,
    n_bootstrap: int = 10_000,
    allow_skip: bool = False,
    allow_transformers_v5: bool = False,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    required_paths: dict[str, Any] = {"model_dir": cfg.get("model_dir")}
    if not allow_skip:
        required_paths.update({
            "val128_gold_items": cfg.get("val128_gold_items"),
            "val128_k2_targets": cfg.get("val128_k2_targets"),
            "dense_gold": cfg["dense_adapters"].get("dense_gold"),
            "dense_k2": cfg["dense_adapters"].get("dense_k2"),
            "dense_offgrpo": cfg["dense_adapters"].get("dense_offgrpo"),
            "gold_r1_s42": cfg["sparse_arms"]["gold_r1_s42"]["ckpt_dir"],
            "gold_r1_s43": cfg["sparse_arms"]["gold_r1_s43"]["ckpt_dir"],
            "k2_r1_s42": cfg["sparse_arms"]["k2_r1_s42"]["ckpt_dir"],
            "k2_r1_s43": cfg["sparse_arms"]["k2_r1_s43"]["ckpt_dir"],
            "distill_r2_ckpt": cfg.get("distill_r2_ckpt"),
            "shared_base_stream": cfg.get("shared_base_stream"),
        })
    pkg_versions = pdc.preflight_check(
        required_paths, require_peft=True, allow_transformers_v5=allow_transformers_v5
    )

    pdc.set_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = cfg["model_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pdc.write_json_atomic(out_dir / "config.json", {
        "stage": "phase_d_stage1_ce_decomp",
        "model_dir": model_dir,
        "n_bootstrap": int(n_bootstrap),
        "allow_skip": bool(allow_skip),
        "packages": pkg_versions,
        "precision_mode": "strict_fp32",
        "paths": dict(cfg),
    })

    print(f"Loading model in strict FP32 from {model_dir} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None}
    special_ids.update({pdc.DEFAULT_IM_END_ID, pdc.DEFAULT_ENDOFTEXT_ID})

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).to(device)
    model.eval()
    rm.install(model, rank=1, seed=42, mask_init=1.0)

    invariant_failures: list[str] = []
    results: dict[str, Any] = {
        "env": pdc.runtime_env_info("strict_fp32"),
        "arms": {},
        "skipped": {},
        "invariant_failures": invariant_failures,
    }

    # --- SFT Regimes: Gold & Self-Distilled k=2 ---
    sft_specs = [
        ("gold", cfg.get("val128_gold_items"), cfg["dense_adapters"].get("dense_gold"), [
            ("gold_r1_s42", cfg["sparse_arms"]["gold_r1_s42"]["ckpt_dir"], None),
            ("gold_r1_s43", cfg["sparse_arms"]["gold_r1_s43"]["ckpt_dir"], None),
            ("gold_r1_s43_no_calc_writers", cfg["sparse_arms"]["gold_r1_s43"]["ckpt_dir"], GOLD_S43_SYNTAX_WRITERS),
        ]),
        ("k2", cfg.get("val128_k2_targets"), cfg["dense_adapters"].get("dense_k2"), [
            ("k2_r1_s42", cfg["sparse_arms"]["k2_r1_s42"]["ckpt_dir"], None),
            ("k2_r1_s43", cfg["sparse_arms"]["k2_r1_s43"]["ckpt_dir"], None),
        ]),
    ]

    for regime, items_path, dense_dir, sparse_list in sft_specs:
        if not items_path or not dense_dir or not Path(items_path).is_file() or not Path(dense_dir).is_dir():
            msg = f"missing items={items_path} or dense={dense_dir}"
            if not allow_skip:
                raise FileNotFoundError(f"[{regime}] {msg}")
            results["skipped"][regime] = msg
            continue
        items = pb.load_val_items_generic(items_path)
        item_tags = [_response_slice_and_tags(it, tokenizer, special_ids)[3] for it in items]

        print(f"\n[{regime}] Computing Base & Dense per-token FP32 NLL on {len(items)} val items ...")
        with rm.off(model):
            nll_base = compute_per_token_nll(model, items, device)
        with pb.dense_lora_overlay(model, dense_dir):
            nll_dense = compute_per_token_nll(model, items, device)

        tot_tok = sum(len(x) for x in nll_base)
        ce_base = float(sum(x.sum() for x in nll_base) / tot_tok)
        ce_dense = float(sum(x.sum() for x in nll_dense) / tot_tok)
        d_gain = ce_base - ce_dense
        print(f"  Base CE={ce_base:.6f} | Dense CE={ce_dense:.6f} | ΔCE_dense={d_gain:.6f} (tot_tok={tot_tok})")
        if regime in LOGGED_DENSE_CE_GAIN:
            ref_diff = abs(d_gain - LOGGED_DENSE_CE_GAIN[regime])
            if ref_diff >= 5e-4:
                invariant_failures.append(
                    f"{regime}: |dCE_dense({d_gain:.6f}) - logged({LOGGED_DENSE_CE_GAIN[regime]:.6f})|={ref_diff:.6f} >= 5e-4"
                )

        for arm_name, ckpt_dir, ablate_list in sparse_list:
            if not ckpt_dir or not Path(ckpt_dir).exists():
                msg = f"missing ckpt={ckpt_dir}"
                if not allow_skip:
                    raise FileNotFoundError(f"[{arm_name}] {msg}")
                results["skipped"][arm_name] = msg
                continue
            print(f"  [{arm_name}] Loading sparse checkpoint (ablate={ablate_list}) ...")
            pb.load_sparse_rewire_state(model, ckpt_dir)
            if ablate_list:
                with pb.ablate_sparse_neurons(model, ablate_list):
                    nll_sparse = compute_per_token_nll(model, items, device)
            else:
                nll_sparse = compute_per_token_nll(model, items, device)

            problems = []
            for nb, nd, ns, tags in zip(nll_base, nll_dense, nll_sparse, item_tags):
                problems.append({
                    "g_dense": (nb - nd).tolist(),
                    "g_sparse": (nb - ns).tolist(),
                    "tags": tags,
                })
            decomp = pdc.aggregate_token_gains(problems, n_bootstrap=n_bootstrap, seed=42)
            decomp["metric"] = "ce_gain_nats"
            decomp["ce_base"] = round(ce_base, 6)
            decomp["ce_dense"] = round(ce_dense, 6)
            decomp["ce_sparse"] = round(float(sum(x.sum() for x in nll_sparse) / tot_tok), 6)
            if regime in LOGGED_DENSE_CE_GAIN:
                decomp["logged_ref_delta_ce_dense"] = LOGGED_DENSE_CE_GAIN[regime]
                decomp["ref_delta_diff"] = round(abs(d_gain - LOGGED_DENSE_CE_GAIN[regime]), 6)
            results["arms"][arm_name] = decomp
            _save_npz(out_dir / f"per_token_gains_{arm_name}.npz", problems)
            _print_summary_table(arm_name, decomp, "coarse")
            _print_summary_table(arm_name, decomp, "fine")

    # Always flush SFT results before GRPO block and before any exception propagates
    out_json = out_dir / "ce_decomp_summary.json"
    pdc.write_json_atomic(out_json, results)

    try:
        # --- Offline GRPO (distill-r2 4 binary mid-layer neurons): Exact Full-Vocab FP64 Forward KL ---
        grpo_dense = cfg["dense_adapters"].get("dense_offgrpo")
        grpo_sparse = cfg.get("distill_r2_ckpt")
        stream_path = cfg.get("shared_base_stream")
        if (
            grpo_dense and grpo_sparse and stream_path
            and Path(grpo_dense).is_dir() and Path(grpo_sparse).exists() and Path(stream_path).is_file()
        ):
            items = pdc.load_items_or_sequences(stream_path)
            item_tags = [_response_slice_and_tags(it, tokenizer, special_ids)[3] for it in items]
            print(f"\n[offgrpo_distill_r2] Computing exact full-vocab FP64 Forward KL on {len(items)} base items ...")
            kl_base, kl_sparse = compute_paired_forward_kl_per_token(model, grpo_dense, grpo_sparse, items, device)
            problems = []
            for kb, ks, tags in zip(kl_base, kl_sparse, item_tags):
                problems.append({
                    "g_dense": kb.tolist(),
                    "g_sparse": (kb - ks).tolist(),
                    "tags": tags,
                })
            decomp = pdc.aggregate_token_gains(problems, n_bootstrap=n_bootstrap, seed=42)
            decomp["metric"] = "forward_kl_nats"
            overall_rec = decomp["coarse"].get("overall_recovery")
            decomp["logged_ref_kl_recovery"] = LOGGED_GRPO_KL_RECOVERY
            if overall_rec is not None:
                rec_diff = abs(float(overall_rec) - LOGGED_GRPO_KL_RECOVERY)
                decomp["ref_kl_rec_diff"] = round(rec_diff, 6)
                if rec_diff >= 0.03:
                    invariant_failures.append(
                        f"offgrpo_distill_r2_4n: |kl_rec({overall_rec:.6f}) - logged({LOGGED_GRPO_KL_RECOVERY:.6f})|={rec_diff:.6f} >= 0.03"
                    )
            results["arms"]["offgrpo_distill_r2_4n"] = decomp
            _save_npz(out_dir / "per_token_gains_offgrpo_distill_r2_4n.npz", problems)
            _print_summary_table("offgrpo_distill_r2_4n", decomp, "coarse")
            _print_summary_table("offgrpo_distill_r2_4n", decomp, "fine")
        else:
            msg = f"missing dense={grpo_dense}, sparse={grpo_sparse}, or stream={stream_path}"
            if not allow_skip:
                raise FileNotFoundError(f"[offgrpo_distill_r2_4n] {msg}")
            results["skipped"]["offgrpo_distill_r2_4n"] = msg
    finally:
        pdc.write_json_atomic(out_json, results)

    print(f"\nWrote {out_json}")
    if invariant_failures:
        raise AssertionError("Stage 1 spec §2.2 invariants failed:\n  " + "\n  ".join(invariant_failures))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase D Stage 1: Per-Token CE/KL Objective Decomposition")
    ap.add_argument("--model-dir", default=pb.DEFAULT_PATHS["model_dir"])
    ap.add_argument("--artifacts-root", default="/workspace/neuron-audit/c-attribution")
    ap.add_argument("--config", help="Optional JSON overriding default paths (set a path to null to skip with --allow-skip)")
    ap.add_argument("--out-dir", default="/workspace/neuron-audit/c-attribution/phase-d/stage1_ce_decomp")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--allow-skip", action="store_true", help="Allow skipping missing inputs instead of failing fast")
    ap.add_argument("--allow-transformers-v5", action="store_true")
    args = ap.parse_args()

    cfg = build_default_config(args.model_dir, args.artifacts_root)
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v

    run_ce_decomp(
        cfg,
        Path(args.out_dir),
        n_bootstrap=args.bootstrap,
        allow_skip=args.allow_skip,
        allow_transformers_v5=args.allow_transformers_v5,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
