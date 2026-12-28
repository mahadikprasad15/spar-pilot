#!/usr/bin/env python3
"""Phase E Priority 1: B3 Per-Edit & Group-Removal Role/Decile CE Attribution.

Measures fixed-prefix causal loss attribution for every surviving edit and key functional group:
    I_v(t) = CE_{-v}(t) - CE_intact(t)
where positive values mean retaining edit(s) v helped predict token t.

Outputs:
  1. Neuron x token-role CE matrix (mean_I, frequency-weighted weighted_I, share, paired-bootstrap 95% CI).
  2. Neuron x position-decile CE matrix (decile_0..9 + final_16_tokens).
  3. Group x token-role CE matrix with additivity checks (group_I - sum of member single_I).
  4. Cross-regime shared-neuron comparison on common Base rollout banks (e.g. CORE5 / L27 #5147).
  5. Compressed per-token trace arrays (``.npz``) storing role, position, decile, signed Δa, and
     CE under Base, Dense, intact Sparse, and every ablated variant (enables active-write W(t) PR
     and follow-up slicing on CPU without recomputing forward passes).

Note: B3 removes autoregressive divergence by fixing prefixes, but numerical variation, prompt
sampling uncertainty, and interactions between edits remain.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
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
from scripts import run_phase_e_analyze as an  # noqa: E402
from scripts import run_phase_e_causal_ablation as ca  # noqa: E402

POS_BIN_NAMES: tuple[str, ...] = tuple(f"decile_{i}" for i in range(10)) + ("final_16_tokens",)
B3_TRACE_SCHEMA_VERSION = 2


# ==============================================================================
# 1. Variant Plan Builder (Singles + Curated/Dynamic Functional Groups)
# ==============================================================================

def _dedup_variants_with_aliases(
    groups: Sequence[tuple[str, Sequence[tuple[int, int]]]],
) -> list[dict[str, Any]]:
    """Deduplicate variants sharing the exact same neuron tuple while preserving alias names."""
    out: list[dict[str, Any]] = []
    by_neurons: dict[tuple[tuple[int, int], ...], dict[str, Any]] = {}
    seen_names: set[str] = set()
    for name, neurons in groups:
        clean = tuple(sorted({(int(L), int(idx)) for L, idx in neurons}))
        if not clean:
            continue
        if clean in by_neurons:
            if name != by_neurons[clean]["name"] and name not in by_neurons[clean]["aliases"]:
                by_neurons[clean]["aliases"].append(str(name))
            continue
        if name in seen_names:
            continue
        seen_names.add(str(name))
        rec = {
            "name": str(name),
            "neurons": [list(p) for p in clean],
            "is_single": len(clean) == 1,
            "aliases": [],
        }
        by_neurons[clean] = rec
        out.append(rec)
    return out


def build_b3_variant_plan(
    regime: str,
    seed: int,
    survivors: Sequence[Mapping[str, Any]],
    *,
    other_seed_survivors: Sequence[Mapping[str, Any]] | None = None,
    custom_groups: Mapping[str, Sequence[tuple[int, int]]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic B3 single-edit + functional-group plan for ``(regime, seed)``.

    Always includes every single-edit LOO removal. Adds curated functional groups for known
    Gold/k=2/Hard-RFT seeds and falls back cleanly to layer-band groups for fresh seeds (e.g. s44-s46).
    """
    surv_set = {(int(s["layer"]), int(s["idx"])) for s in survivors}
    if not surv_set:
        raise ValueError(f"Empty survivor set for {regime}/s{seed}")

    raw_groups: list[tuple[str, Sequence[tuple[int, int]]]] = []

    # Always include all single-edit LOO removals first so canonical names are loo_l{L}_{idx}
    for L, idx in sorted(surv_set):
        raw_groups.append((f"loo_l{L}_{idx}", [(L, idx)]))

    # Preset groups from B2 (when seed matches a curated preset or k2/hard_rft has CORE5)
    preset_loaded = False
    try:
        preset_plan = ca.build_b2_ablation_plan(
            regime,
            seed,
            survivors,
            other_seed_survivors=other_seed_survivors,
            plan_mode="preset",
        )
        for g in preset_plan:
            raw_groups.append((str(g["name"]), [tuple(p) for p in g["neurons"]]))
        preset_loaded = True
    except ValueError:
        preset_loaded = False

    # Extra regime-specific functional groups for clean P2.3 / P2.4 tests
    reg = str(regime)
    s_int = int(seed)
    if reg == "gold" and s_int == 42:
        for gname, members in (
            ("group_early_l6", [(6, 3810), (6, 9093)]),
            ("group_mid_struct", [(9, 2879), (15, 7111)]),
            ("group_late_marker", [(20, 2269), (26, 2189)]),
        ):
            present = [n for n in members if n in surv_set]
            if len(present) == len(members):
                raw_groups.append((gname, present))
    elif reg == "gold" and s_int == 43:
        for gname, members in (
            ("group_early_l6", [(6, 11581)]),
            ("group_mid_struct", [(8, 9620), (14, 11141)]),
            ("group_late_marker", [(27, 9267), (31, 8881)]),
        ):
            present = [n for n in members if n in surv_set]
            if len(present) == len(members):
                raw_groups.append((gname, present))
    elif reg == "hard_rft":
        pair = [(27, 5147), (30, 1457)]
        if all(n in surv_set for n in pair):
            raw_groups.append(("ablate_l30_1457_and_l27_5147", pair))

    # Layer-band fallback groups for fresh Gold seeds (s44-s46) or any unmatched seed
    if reg == "gold" and s_int not in (42, 43) or not preset_loaded:
        early = sorted(n for n in surv_set if n[0] <= 12)
        mid = sorted(n for n in surv_set if 13 <= n[0] <= 19)
        late = sorted(n for n in surv_set if n[0] >= 20)
        if 0 < len(early) < len(surv_set):
            raw_groups.append(("group_early_l0_12", early))
        if 0 < len(mid) < len(surv_set):
            raw_groups.append(("group_mid_l13_19", mid))
        if 0 < len(late) < len(surv_set):
            raw_groups.append(("group_late_l20_31", late))

    if custom_groups:
        for gname, members in custom_groups.items():
            clean = sorted({(int(L), int(idx)) for L, idx in members})
            missing = [n for n in clean if n not in surv_set]
            if missing:
                raise ValueError(
                    f"Custom B3 group {gname!r} for {regime}/s{seed} references non-survivor(s): {missing}"
                )
            raw_groups.append((str(gname), clean))

    return _dedup_variants_with_aliases(raw_groups)


# ==============================================================================
# 2. Pure Core: Per-Token NLL + Activation Collector & Bootstrap Aggregator
# ==============================================================================

def _forward_nll_and_acts(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    by_layer: Mapping[int, list[tuple[int, int]]],
    *,
    capture_acts: bool,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Compute FP32 per-token response NLLs and optionally post-gating neuron activations."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    mod_by_layer = {int(m.layer): m for m in pec.fast_rewire_modules(model)}
    n_k = sum(len(v) for v in by_layer.values())

    idx_tensors = {
        L: torch.tensor([n_idx for _, n_idx in pairs], dtype=torch.long, device=device)
        for L, pairs in by_layer.items()
    }
    captured: dict[int, Any] = {}
    hooks = []
    if capture_acts and by_layer:
        def _make_hook(layer_id: int):
            idx_t = idx_tensors[layer_id]

            def _hook(module, inputs, _output):
                gate, up = module.pre_activations(inputs[0])
                captured[layer_id] = (module.act_fn(gate) * up)[0, :, idx_t].detach().float()

            return _hook

        hooks = [mod_by_layer[L].register_forward_hook(_make_hook(L)) for L in by_layer]

    nlls_list: list[np.ndarray] = []
    acts_chunks: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for it in items:
                input_ids = [int(x) for x in it["input_ids"]]
                p_len = int(it["prompt_tokens"])
                t_len = len(input_ids)
                if t_len <= p_len or p_len < 1:
                    nlls_list.append(np.zeros((0,), dtype=np.float32))
                    continue

                labels = [int(x) for x in it["labels"]]
                ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([labels], dtype=torch.long, device=device)

                captured.clear()
                logits = model(input_ids=ids_t, use_cache=False).logits[0, :-1, :].float()
                shift_lbl = lbl_t[0, 1:]
                valid = shift_lbl != -100
                v_nll = F.cross_entropy(logits[valid], shift_lbl[valid], reduction="none").cpu().numpy().astype(np.float32)
                nlls_list.append(v_nll)

                if capture_acts and by_layer:
                    n_v = int(valid.sum().item())
                    mat = np.zeros((n_v, n_k), dtype=np.float32)
                    valid_cpu = valid.cpu().numpy()
                    for L, pairs in by_layer.items():
                        act_L = captured[L][: t_len - 1].cpu().numpy()
                        act_v = act_L[valid_cpu]
                        for local_k, (global_col, _) in enumerate(pairs):
                            mat[:, global_col] = act_v[:, local_k]
                    acts_chunks.append(mat)
    finally:
        for h in hooks:
            h.remove()

    if capture_acts and by_layer:
        acts_all = np.concatenate(acts_chunks, axis=0) if acts_chunks else np.zeros((0, n_k), dtype=np.float32)
        return nlls_list, acts_all
    return nlls_list, None


def _bootstrap_weighted_ci(
    prob_sums: np.ndarray,
    prob_token_counts: np.ndarray,
    boot_indices: np.ndarray,
) -> list[float]:
    """Ratio bootstrap CI: resamples each question's valid token count alongside its loss sum."""
    if prob_sums.size == 0 or prob_token_counts.size == 0 or boot_indices.size == 0:
        return [0.0, 0.0]
    num = prob_sums[boot_indices].sum(axis=1)
    den = prob_token_counts[boot_indices].sum(axis=1)
    valid = den > 0
    if not np.any(valid):
        return [0.0, 0.0]
    draws = num[valid] / den[valid]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [round(float(lo), 8), round(float(hi), 8)]


def _aggregate_bucket_stats(
    i_tok: np.ndarray,
    bucket_mask: np.ndarray,
    item_idx_arr: np.ndarray,
    n_items: int,
    n_total_tok: int,
    prob_token_counts: np.ndarray,
    total_i_sum: float,
    boot_indices: np.ndarray,
) -> dict[str, Any]:
    cnt = int(np.sum(bucket_mask))
    if cnt == 0:
        return {
            "n_tokens": 0,
            "mean_I": 0.0,
            "weighted_I": 0.0,
            "share_of_total_I": None,
            "ci95_weighted_I": [0.0, 0.0],
        }
    vals = i_tok[bucket_mask]
    s = float(np.sum(vals))
    prob_sums = np.bincount(item_idx_arr[bucket_mask], weights=vals, minlength=n_items).astype(np.float64)
    return {
        "n_tokens": cnt,
        "mean_I": round(s / float(cnt), 8),
        "weighted_I": round(s / float(max(n_total_tok, 1)), 8),
        "share_of_total_I": round(s / total_i_sum, 6) if abs(total_i_sum) > 1e-12 else None,
        "ci95_weighted_I": _bootstrap_weighted_ci(prob_sums, prob_token_counts, boot_indices),
    }


def compute_bank_sha256(items: Sequence[Mapping[str, Any]]) -> str:
    """Content-addressed hash over ordered item IDs, input_ids, labels, and termination flags."""
    rows = [
        {
            "id": str(it.get("id", i)),
            "input_ids": [int(x) for x in it["input_ids"]],
            "labels": [int(x) for x in it["labels"]],
            "capped": bool(it.get("capped", False)),
            "truncated_to_max_seq_len": bool(it.get("truncated_to_max_seq_len", False)),
        }
        for i, it in enumerate(items)
    ]
    return pec.compute_identity_sha256({
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "rows": rows,
    })


def compute_b3_model_bank_attribution(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    survivors: Sequence[Mapping[str, Any]],
    variants: Sequence[Mapping[str, Any]],
    base_nlls: Sequence[np.ndarray],
    dense_nlls: Sequence[np.ndarray] | None = None,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute B3 per-edit & group role/decile CE attribution plus compact trace arrays.

    Returns ``(summary_dict, trace_dict)`` suitable for JSON and compressed ``.npz`` serialization.
    """
    prev_gates = [m.gate for m in pec.fast_rewire_modules(model)]
    pec.set_fast_rewire_gate(model, None)
    was_training = model.training
    model.eval()

    surv_list = sorted(survivors, key=lambda r: (int(r["layer"]), int(r["idx"])))
    by_layer: dict[int, list[tuple[int, int]]] = {}
    for col_idx, s in enumerate(surv_list):
        by_layer.setdefault(int(s["layer"]), []).append((col_idx, int(s["idx"])))

    role_names = list(pec.EXTENDED_TOKEN_CATEGORIES)
    role_to_id = {name: i for i, name in enumerate(role_names)}

    # Build aligned per-token metadata using exact valid label mask
    item_idx_chunks: list[np.ndarray] = []
    pos_idx_chunks: list[np.ndarray] = []
    decile_chunks: list[np.ndarray] = []
    tail16_chunks: list[np.ndarray] = []
    role_id_chunks: list[np.ndarray] = []
    item_ids: list[str] = []
    base_chunks: list[np.ndarray] = []
    dense_chunks: list[np.ndarray] = []

    for i_idx, it in enumerate(items):
        input_ids = [int(x) for x in it["input_ids"]]
        labels = [int(x) for x in it["labels"]]
        p_len = int(it["prompt_tokens"])
        item_ids.append(str(it.get("id", i_idx)))
        if len(input_ids) <= p_len or p_len < 1:
            continue
        resp_ids = input_ids[p_len:]
        resp_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in resp_ids]
        ext_cats = pec.classify_extended_response_tokens(
            resp_ids,
            resp_strs,
            gold_str=it.get("gold"),
            answer_format=str(it.get("answer_format", "gsm8k_numeric")),
            special_ids=pec.LLAMA3_SPECIAL_IDS,
        )
        # Align strictly to shift_lbl != -100 (labels[1:])
        shift_lbl = labels[1:]
        valid_pos = [pos for pos, lb in enumerate(shift_lbl) if lb != -100]
        n_v = len(valid_pos)
        if n_v != len(base_nlls[i_idx]):
            raise AssertionError(
                f"Base NLL length mismatch on item {item_ids[-1]}: valid_pos={n_v} vs base_nll={len(base_nlls[i_idx])}"
            )
        # Map predicting position pos -> response token index (pos + 1 - p_len)
        r_ids = np.empty(n_v, dtype=np.int16)
        p_pos = np.empty(n_v, dtype=np.int32)
        d_ids = np.empty(n_v, dtype=np.int8)
        t16 = np.zeros(n_v, dtype=bool)
        n_ans = len(resp_ids)
        tail16_start = max(0, n_ans - 16)
        for j, pos in enumerate(valid_pos):
            r_idx = pos + 1 - p_len
            p_pos[j] = r_idx
            if 0 <= r_idx < n_ans:
                r_ids[j] = role_to_id[ext_cats[r_idx]]
                d_ids[j] = min(9, int((r_idx * 10) // max(n_ans, 1)))
                t16[j] = r_idx >= tail16_start
            else:
                r_ids[j] = role_to_id["intermediate_prose"]
                d_ids[j] = 0
        item_idx_chunks.append(np.full(n_v, i_idx, dtype=np.int32))
        pos_idx_chunks.append(p_pos)
        decile_chunks.append(d_ids)
        tail16_chunks.append(t16)
        role_id_chunks.append(r_ids)
        base_chunks.append(np.asarray(base_nlls[i_idx], dtype=np.float32))
        if dense_nlls is not None:
            dense_chunks.append(np.asarray(dense_nlls[i_idx], dtype=np.float32))

    item_idx_arr = np.concatenate(item_idx_chunks) if item_idx_chunks else np.zeros((0,), dtype=np.int32)
    pos_idx_arr = np.concatenate(pos_idx_chunks) if pos_idx_chunks else np.zeros((0,), dtype=np.int32)
    decile_arr = np.concatenate(decile_chunks) if decile_chunks else np.zeros((0,), dtype=np.int8)
    tail16_arr = np.concatenate(tail16_chunks) if tail16_chunks else np.zeros((0,), dtype=bool)
    role_id_arr = np.concatenate(role_id_chunks) if role_id_chunks else np.zeros((0,), dtype=np.int16)
    ce_base_arr = np.concatenate(base_chunks) if base_chunks else np.zeros((0,), dtype=np.float32)
    ce_dense_arr = (
        np.concatenate(dense_chunks)
        if (dense_nlls is not None and dense_chunks)
        else np.full_like(ce_base_arr, np.nan)
    )

    n_items = len(items)
    n_total_tok = int(ce_base_arr.size)
    n_k = len(surv_list)

    try:
        # 1. Base activations (fast_rewire_off)
        with pec.fast_rewire_off(model):
            _, base_acts = _forward_nll_and_acts(model, items, by_layer, capture_acts=True)
        # 2. Intact NLLs + activations
        intact_nlls, intact_acts = _forward_nll_and_acts(model, items, by_layer, capture_acts=True)
        ce_intact_arr = np.concatenate(intact_nlls) if intact_nlls else np.zeros((0,), dtype=np.float32)
        if base_acts is None or intact_acts is None:
            delta_a_arr = np.zeros((n_total_tok, n_k), dtype=np.float32)
        else:
            delta_a_arr = (intact_acts - base_acts).astype(np.float32)

        # 3. Every ablation variant
        ce_abl_mat = np.zeros((len(variants), n_total_tok), dtype=np.float32)
        variant_names: list[str] = []
        for vi, var in enumerate(variants):
            variant_names.append(str(var["name"]))
            n_pairs = [(int(p[0]), int(p[1])) for p in var["neurons"]]
            with pec.fast_rewire_ablate_neurons(model, n_pairs, strict_active=True):
                abl_nlls, _ = _forward_nll_and_acts(model, items, by_layer, capture_acts=False)
            ce_abl_mat[vi] = np.concatenate(abl_nlls) if abl_nlls else np.zeros((0,), dtype=np.float32)
    finally:
        for m, g in zip(pec.fast_rewire_modules(model), prev_gates):
            m.gate = g
        if was_training:
            model.train()

    # Bootstrap resampling indices (paired by question ID)
    rng = np.random.default_rng(int(seed))
    boot_n = max(0, int(n_bootstrap))
    boot_indices = rng.integers(0, max(n_items, 1), size=(boot_n, n_items)) if (boot_n > 0 and n_items > 0) else np.zeros((0, 0), dtype=np.int64)

    # Precompute masks
    role_masks = {rname: (role_id_arr == rid) for rid, rname in enumerate(role_names)}
    pos_masks = {f"decile_{d}": (decile_arr == d) for d in range(10)}
    pos_masks["final_16_tokens"] = tail16_arr

    # Overall baselines
    ce_base_mean = float(np.mean(ce_base_arr)) if n_total_tok else 0.0
    ce_intact_mean = float(np.mean(ce_intact_arr)) if n_total_tok else 0.0
    ce_dense_mean = float(np.nanmean(ce_dense_arr)) if (n_total_tok and dense_nlls is not None) else None
    delta_ce_intact = ce_base_mean - ce_intact_mean
    delta_ce_dense = (ce_base_mean - ce_dense_mean) if ce_dense_mean is not None else None

    # Per-neuron intact signed Δa summary
    neuron_delta_a: list[dict[str, Any]] = []
    for k_i, s in enumerate(surv_list):
        da_col = delta_a_arr[:, k_i].astype(np.float64) if n_total_tok else np.zeros((0,), dtype=np.float64)
        mean_da = float(np.mean(da_col)) if n_total_tok else 0.0
        mean_abs = float(np.mean(np.abs(da_col))) if n_total_tok else 0.0
        by_role_da = {}
        for rname, rmask in role_masks.items():
            cnt = int(np.sum(rmask))
            by_role_da[rname] = round(float(np.mean(da_col[rmask])), 6) if cnt > 0 else 0.0
        neuron_delta_a.append({
            "layer": int(s["layer"]),
            "idx": int(s["idx"]),
            "mean_delta_a": round(mean_da, 6),
            "mean_abs_delta_a": round(mean_abs, 6),
            "sign_coherence": round(abs(mean_da) / max(mean_abs, 1e-12), 4) if mean_abs > 1e-12 else 0.0,
            "by_role_mean_delta_a": by_role_da,
        })

    # Precompute each question's total valid token count across ALL roles (shared bootstrap denominator)
    prob_token_counts = (
        np.bincount(item_idx_arr, minlength=n_items).astype(np.float64)
        if n_total_tok
        else np.zeros((n_items,), dtype=np.float64)
    )
    n_capped_items = sum(1 for it in items if bool(it.get("capped", False)))
    n_terminated_nat = sum(1 for it in items if bool(it.get("terminated_naturally", False)))

    # Per-variant attribution tables
    single_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    variant_reports: list[dict[str, Any]] = []
    for vi, var in enumerate(variants):
        i_tok = (ce_abl_mat[vi] - ce_intact_arr).astype(np.float64)
        total_i_sum = float(np.sum(i_tok))
        total_weighted_i = total_i_sum / float(max(n_total_tok, 1))
        prob_sums_tot = np.bincount(item_idx_arr, weights=i_tok, minlength=n_items).astype(np.float64) if n_total_tok else np.zeros((n_items,), dtype=np.float64)

        by_role = {
            rname: _aggregate_bucket_stats(i_tok, rmask, item_idx_arr, n_items, n_total_tok, prob_token_counts, total_i_sum, boot_indices)
            for rname, rmask in role_masks.items()
        }
        by_pos = {
            pname: _aggregate_bucket_stats(i_tok, pmask, item_idx_arr, n_items, n_total_tok, prob_token_counts, total_i_sum, boot_indices)
            for pname, pmask in pos_masks.items()
        }
        rep: dict[str, Any] = {
            "name": str(var["name"]),
            "aliases": list(var.get("aliases", [])),
            "neurons": [[int(p[0]), int(p[1])] for p in var["neurons"]],
            "n_ablated": len(var["neurons"]),
            "is_single": bool(var.get("is_single", len(var["neurons"]) == 1)),
            "overall": {
                "n_tokens": n_total_tok,
                "ce_ablated_mean": round(float(np.mean(ce_abl_mat[vi])) if n_total_tok else 0.0, 6),
                "total_weighted_I": round(total_weighted_i, 8),
                "ci95_total_weighted_I": _bootstrap_weighted_ci(prob_sums_tot, prob_token_counts, boot_indices),
                "frac_of_intact_gain": round(total_weighted_i / delta_ce_intact, 6) if abs(delta_ce_intact) > 1e-12 else None,
                "frac_of_dense_gain": round(total_weighted_i / delta_ce_dense, 6) if (delta_ce_dense is not None and abs(delta_ce_dense) > 1e-12) else None,
            },
            "by_role": by_role,
            "by_position": by_pos,
        }
        variant_reports.append(rep)
        if rep["is_single"]:
            pair = (int(rep["neurons"][0][0]), int(rep["neurons"][0][1]))
            single_lookup[pair] = rep

    # Additivity checks for every multi-neuron group whose member singles were evaluated
    for rep in variant_reports:
        if rep["is_single"]:
            continue
        members = [(int(p[0]), int(p[1])) for p in rep["neurons"]]
        if all(m in single_lookup for m in members):
            sum_tot = sum(single_lookup[m]["overall"]["total_weighted_I"] for m in members)
            grp_tot = rep["overall"]["total_weighted_I"]
            by_role_add: dict[str, Any] = {}
            for rname in role_names:
                s_w = sum(single_lookup[m]["by_role"][rname]["weighted_I"] for m in members)
                g_w = rep["by_role"][rname]["weighted_I"]
                by_role_add[rname] = {
                    "sum_singles_weighted_I": round(s_w, 8),
                    "group_weighted_I": round(g_w, 8),
                    "interaction_I": round(g_w - s_w, 8),
                }
            rep["additivity"] = {
                "sum_singles_weighted_I": round(sum_tot, 8),
                "group_weighted_I": round(grp_tot, 8),
                "interaction_I": round(grp_tot - sum_tot, 8),
                "by_role": by_role_add,
            }

    summary = {
        "n_items": n_items,
        "n_capped_items": n_capped_items,
        "n_terminated_naturally_items": n_terminated_nat,
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "n_tokens": n_total_tok,
        "n_survivors": n_k,
        "n_variants": len(variant_reports),
        "n_bootstrap": boot_n,
        "baseline": {
            "ce_base_mean": round(ce_base_mean, 6),
            "ce_dense_mean": round(ce_dense_mean, 6) if ce_dense_mean is not None else None,
            "ce_intact_mean": round(ce_intact_mean, 6),
            "delta_ce_intact": round(delta_ce_intact, 6),
            "delta_ce_dense": round(delta_ce_dense, 6) if delta_ce_dense is not None else None,
            "intact_recovery_vs_dense": round(delta_ce_intact / delta_ce_dense, 6) if (delta_ce_dense is not None and abs(delta_ce_dense) > 1e-12) else None,
        },
        "neuron_delta_a": neuron_delta_a,
        "variants": variant_reports,
    }

    trace = {
        "trace_schema_version": np.int32(B3_TRACE_SCHEMA_VERSION),
        "rollout_join_version": np.asarray(an.ROLLOUT_JOIN_VERSION),
        "item_idx": item_idx_arr,
        "pos_idx": pos_idx_arr,
        "decile": decile_arr,
        "final_16": tail16_arr.astype(np.uint8),
        "role_id": role_id_arr,
        "role_names": np.asarray(role_names, dtype=object),
        "item_ids": np.asarray(item_ids, dtype=object),
        "survivor_ids": np.asarray([f"L{int(s['layer'])}#{int(s['idx'])}" for s in surv_list], dtype=object),
        "variant_names": np.asarray(variant_names, dtype=object),
        "ce_base": ce_base_arr,
        "ce_dense": ce_dense_arr,
        "ce_intact": ce_intact_arr,
        "delta_a_intact": delta_a_arr,
        "ce_ablated": ce_abl_mat,
    }
    return summary, trace


# ==============================================================================
# 3. Cross-Regime Shared-Neuron Comparison Builder
# ==============================================================================

def build_cross_regime_shared_comparison(
    all_results: Mapping[str, Mapping[str, Any]],
    common_banks: Sequence[str] = ("gsm8k_base_rollout", "math500_base_rollout"),
) -> dict[str, Any]:
    """Compare single-edit B3 loss attribution & signed Δa across regimes for shared neuron IDs."""
    out: dict[str, Any] = {}
    for bank in common_banks:
        by_neuron: dict[str, dict[str, Any]] = {}
        regimes_by_neuron: dict[str, set[str]] = {}
        for model_name, mdata in all_results.items():
            bdata = (mdata.get("banks") or {}).get(bank)
            if not bdata:
                continue
            regime = str(mdata["regime"])
            da_map = {f"L{r['layer']}#{r['idx']}": r for r in bdata.get("neuron_delta_a", [])}
            for vrep in bdata.get("variants", []):
                if not vrep.get("is_single"):
                    continue
                L, idx = int(vrep["neurons"][0][0]), int(vrep["neurons"][0][1])
                nid = f"L{L}#{idx}"
                regimes_by_neuron.setdefault(nid, set()).add(regime)
                da_rec = da_map.get(nid, {})
                by_neuron.setdefault(nid, {})[model_name] = {
                    "regime": regime,
                    "overall_weighted_I": vrep["overall"]["total_weighted_I"],
                    "ci95_total_weighted_I": vrep["overall"]["ci95_total_weighted_I"],
                    "mean_delta_a": da_rec.get("mean_delta_a"),
                    "by_role_weighted_I": {rn: rv["weighted_I"] for rn, rv in vrep["by_role"].items()},
                    "by_role_mean_I": {rn: rv["mean_I"] for rn, rv in vrep["by_role"].items()},
                    "by_role_mean_delta_a": da_rec.get("by_role_mean_delta_a", {}),
                }
        shared = {
            nid: entries
            for nid, entries in sorted(by_neuron.items())
            if len(regimes_by_neuron.get(nid, ())) >= 2
        }
        out[bank] = shared
    return out


# ==============================================================================
# 4. Multi-Regime GPU Driver
# ==============================================================================

def _find_base_rollout_responses(
    work_root: Path,
    mirror_root: Path | None,
    regime: str,
    bench_subdir: str,
) -> Path | None:
    candidates: list[Path] = []
    for base_root in ([work_root] + ([mirror_root] if mirror_root else [])):
        for src in (regime, "gold", "scout"):
            candidates.append(base_root / src / bench_subdir / "base" / "responses.jsonl")
    return next((p for p in candidates if p.is_file()), None)


def validate_b3_inventory(
    *,
    regimes: Sequence[str],
    seeds: Sequence[int],
    banks_req: Sequence[str],
    include_random_controls: Sequence[str],
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    allow_missing_dense: bool = False,
) -> dict[str, Any]:
    """Fail-loud preflight checking every requested regime/seed/control/bank BEFORE GPU work or writes."""
    missing_required: list[str] = []
    missing_optional: list[str] = []
    expected_models_by_regime: dict[str, list[str]] = {}
    sparse_paths: dict[str, dict[str, Path]] = {}
    control_paths: dict[str, dict[str, Path]] = {}
    dense_dirs: dict[str, Path] = {}

    for reg in regimes:
        rdir = work_root / reg
        mrdir = (mirror_root / reg) if mirror_root else None
        expected_models_by_regime[reg] = []

        if "recipe_val" in banks_req:
            r_data = pec.ensure_regime_data_files_from_mirror(reg, data_dir, work_root, mirror_root, splits=("val",))
            val_path = r_data / f"{reg}_val.jsonl"
            if not val_path.is_file():
                missing_required.append(f"val:{reg}:{val_path}")

        dense_dir = rdir / f"dense_{reg}" / "adapter"
        if mrdir is not None and not (dense_dir / "adapter_model.safetensors").is_file():
            pec.ensure_unit_present_from_mirror(
                rdir / f"dense_{reg}",
                mrdir / f"dense_{reg}",
                required_rel_files=("adapter/adapter_model.safetensors",),
            )
        if (dense_dir / "adapter_model.safetensors").is_file():
            dense_dirs[reg] = dense_dir
        elif allow_missing_dense:
            missing_optional.append(f"dense:{reg}:{dense_dir}")
        else:
            missing_required.append(f"dense:{reg}:{dense_dir}")

        for s in seeds:
            mname = f"{reg}_sparse_s{int(s)}"
            expected_models_by_regime[reg].append(mname)
            sdir = rdir / f"sparse_{reg}_s{int(s)}"
            if mrdir is not None and (not (sdir / "rewire_state.safetensors").is_file() or not (sdir / "survivors.json").is_file()):
                pec.ensure_unit_present_from_mirror(
                    sdir,
                    mrdir / f"sparse_{reg}_s{int(s)}",
                    required_rel_files=("rewire_state.safetensors", "survivors.json"),
                )
            st = sdir / "rewire_state.safetensors"
            sp = sdir / "survivors.json"
            if not (st.is_file() and sp.is_file()):
                missing_required.append(f"sparse:{mname}:{sdir}")
            else:
                sparse_paths[mname] = {"state_path": st, "surv_path": sp}

        if reg == "gold" and include_random_controls:
            for mtok in include_random_controls:
                full_m = f"gold_layer_norm_matched_{mtok}" if mtok.startswith("m") else str(mtok)
                expected_models_by_regime[reg].append(full_m)
                cdir = rdir / "controls" / full_m
                if mrdir is not None and (not (cdir / "rewire_state.safetensors").is_file() or not (cdir / "survivors.json").is_file()):
                    pec.ensure_unit_present_from_mirror(
                        cdir,
                        mrdir / "controls" / full_m,
                        required_rel_files=("rewire_state.safetensors", "survivors.json"),
                    )
                st = cdir / "rewire_state.safetensors"
                sp = cdir / "survivors.json"
                if not (st.is_file() and sp.is_file()):
                    missing_required.append(f"control:{full_m}:{cdir}")
                else:
                    control_paths[full_m] = {"state_path": st, "surv_path": sp}

    if "gsm8k_base_rollout" in banks_req:
        g_prompts = data_dir / "gsm8k_test1319.jsonl"
        if mirror_root is not None:
            pec.ensure_file_present_from_mirror(g_prompts, mirror_root / "data" / "gsm8k_test1319.jsonl")
        g_resp = _find_base_rollout_responses(work_root, mirror_root, "gold", "eval_test1319")
        if g_resp is None or not g_prompts.is_file():
            missing_required.append(f"bank:gsm8k_base_rollout:resp={g_resp},prompts={g_prompts}")
    if "math500_base_rollout" in banks_req:
        m_prompts = data_dir / "math500_test.jsonl"
        if mirror_root is not None:
            pec.ensure_file_present_from_mirror(m_prompts, mirror_root / "data" / "math500_test.jsonl")
        m_resp = _find_base_rollout_responses(work_root, mirror_root, "gold", "eval_math500")
        if m_resp is None or not m_prompts.is_file():
            missing_required.append(f"bank:math500_base_rollout:resp={m_resp},prompts={m_prompts}")

    if missing_required:
        raise FileNotFoundError(
            f"B3 preflight inventory failed ({len(missing_required)} missing required input(s)); "
            f"refusing to run or overwrite reports: {missing_required}"
        )
    expected_all = [m for reg in regimes for m in expected_models_by_regime[reg]]
    return {
        "expected_models_by_regime": expected_models_by_regime,
        "expected_models": expected_all,
        "sparse_paths": sparse_paths,
        "control_paths": control_paths,
        "dense_dirs": dense_dirs,
        "missing_optional_inputs": missing_optional,
    }


def run_b3_loss_attribution(
    *,
    regimes: Sequence[str],
    seeds: Sequence[int],
    banks_req: Sequence[str],
    include_random_controls: Sequence[str],
    model_dir: Path,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    val_max_items: int,
    common_max_items: int,
    n_bootstrap: int = 2000,
    output_tag: str = "",
    allow_missing_dense: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    inv = validate_b3_inventory(
        regimes=regimes,
        seeds=seeds,
        banks_req=banks_req,
        include_random_controls=include_random_controls,
        data_dir=data_dir,
        work_root=work_root,
        mirror_root=mirror_root,
        allow_missing_dense=allow_missing_dense,
    )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    b3_run_id = pec.compute_identity_sha256({
        "stage": "phase_e_b3_cross_regime_v2",
        "trace_schema_version": B3_TRACE_SCHEMA_VERSION,
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "regimes": list(regimes),
        "seeds": [int(s) for s in seeds],
        "banks": list(banks_req),
        "include_random_controls": list(include_random_controls),
        "val_max_items": int(val_max_items),
        "common_max_items": int(common_max_items),
        "output_tag": str(output_tag),
    })

    pec.ensure_base_model_present(model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    # Preload common Base rollout banks once (identical prompts & responses across all regimes)
    common_bank_items: dict[str, list[dict[str, Any]]] = {}
    bank_shas: dict[str, str] = {}
    if "gsm8k_base_rollout" in banks_req:
        g_prompts = data_dir / "gsm8k_test1319.jsonl"
        g_resp = _find_base_rollout_responses(work_root, mirror_root, "gold", "eval_test1319")
        assert g_resp is not None
        common_bank_items["gsm8k_base_rollout"] = an._join_responses_with_prompts(
            g_resp, g_prompts, tok, max_items=common_max_items
        )
        bank_shas["gsm8k_base_rollout"] = compute_bank_sha256(common_bank_items["gsm8k_base_rollout"])
    if "math500_base_rollout" in banks_req:
        m_prompts = data_dir / "math500_test.jsonl"
        m_resp = _find_base_rollout_responses(work_root, mirror_root, "gold", "eval_math500")
        assert m_resp is not None
        common_bank_items["math500_base_rollout"] = an._join_responses_with_prompts(
            m_resp, m_prompts, tok, max_items=common_max_items
        )
        bank_shas["math500_base_rollout"] = compute_bank_sha256(common_bank_items["math500_base_rollout"])

    # Load base model once, compute Base NLLs on every bank, and Dense NLLs once per regime
    base_nlls_cache: dict[str, list[np.ndarray]] = {}
    dense_nlls_cache: dict[tuple[str, str], list[np.ndarray]] = {}
    recipe_val_items: dict[str, list[dict[str, Any]]] = {}

    for reg in regimes:
        if "recipe_val" in banks_req:
            r_data = pec.resolve_regime_data_dir(reg, data_dir, work_root)
            v_items = pdc.load_items_or_sequences(r_data / f"{reg}_val.jsonl")
            v_items.sort(key=lambda r: str(r.get("id", "")))
            if val_max_items > 0:
                v_items = v_items[: int(val_max_items)]
            recipe_val_items[reg] = v_items
            bank_shas[f"recipe_val:{reg}"] = compute_bank_sha256(v_items)

    print(f"[B3] Loading Base model for Base + Dense NLL caching ({list(regimes)}, run_id={b3_run_id[:12]}) ...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    base_model.eval()
    for bname, bitems in common_bank_items.items():
        base_nlls_cache[bname] = an._per_token_nll_list(base_model, bitems, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID)
    for reg, v_items in recipe_val_items.items():
        base_nlls_cache[f"recipe_val:{reg}"] = an._per_token_nll_list(
            base_model, v_items, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID
        )

    for reg in regimes:
        dense_dir = inv["dense_dirs"].get(reg)
        if dense_dir is None:
            continue
        peft_m = PeftModel.from_pretrained(base_model, str(dense_dir))
        peft_m.eval()
        for bname, bitems in common_bank_items.items():
            dense_nlls_cache[(reg, bname)] = an._per_token_nll_list(
                peft_m, bitems, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID
            )
        if reg in recipe_val_items:
            dense_nlls_cache[(reg, "recipe_val")] = an._per_token_nll_list(
                peft_m, recipe_val_items[reg], pad_token_id=pec.LLAMA3_END_OF_TEXT_ID
            )
        base_model = peft_m.unload()
        del peft_m
        gc.collect()
        torch.cuda.empty_cache()

    # Install FastRewireMLP once for all sparse & control models
    pec.install_fast_rewire(base_model, rank=1, seed=42)
    pec.set_fast_rewire_gate(base_model, None)

    tag_suffix = f"_{output_tag}" if output_tag else ""
    traces_dir = work_root / "analysis" / f"b3_traces{tag_suffix}"
    traces_dir.mkdir(parents=True, exist_ok=True)
    m_traces_dir = (mirror_root / "analysis" / f"b3_traces{tag_suffix}") if mirror_root else None

    all_models_report: dict[str, Any] = {}
    staged_reg_reports: list[tuple[str, Path, Path | None, dict[str, Any]]] = []
    manifest_entries: list[dict[str, Any]] = []

    for reg in regimes:
        rdir = work_root / reg
        mrdir = (mirror_root / reg) if mirror_root else None
        reg_models: list[dict[str, Any]] = []
        surv_by_seed: dict[int, list[dict[str, Any]]] = {}
        for s in seeds:
            mname = f"{reg}_sparse_s{int(s)}"
            paths = inv["sparse_paths"][mname]
            surv_by_seed[int(s)] = json.loads(paths["surv_path"].read_text(encoding="utf-8"))
        for s in seeds:
            s_int = int(s)
            mname = f"{reg}_sparse_s{s_int}"
            paths = inv["sparse_paths"][mname]
            other_s = next((int(x) for x in seeds if int(x) != s_int and int(x) in surv_by_seed), None)
            plan = build_b3_variant_plan(
                reg,
                s_int,
                surv_by_seed[s_int],
                other_seed_survivors=surv_by_seed.get(other_s) if other_s is not None else None,
            )
            reg_models.append({
                "name": mname,
                "kind": "sparse",
                "seed": s_int,
                "state_path": paths["state_path"],
                "surv_path": paths["surv_path"],
                "survivors": surv_by_seed[s_int],
                "variants": plan,
            })
        if reg == "gold" and include_random_controls:
            for mtok in include_random_controls:
                full_m = f"gold_layer_norm_matched_{mtok}" if mtok.startswith("m") else str(mtok)
                paths = inv["control_paths"][full_m]
                r_surv = json.loads(paths["surv_path"].read_text(encoding="utf-8"))
                singles = _dedup_variants_with_aliases(
                    [(f"loo_l{int(x['layer'])}_{int(x['idx'])}", [(int(x["layer"]), int(x["idx"]))]) for x in r_surv]
                )
                reg_models.append({
                    "name": full_m,
                    "kind": "random_lnm",
                    "seed": None,
                    "state_path": paths["state_path"],
                    "surv_path": paths["surv_path"],
                    "survivors": r_surv,
                    "variants": singles,
                })

        reg_out: dict[str, Any] = {
            "stage": "phase_e_b3_loss_attribution_v2",
            "complete": True,
            "b3_run_id": b3_run_id,
            "trace_schema_version": B3_TRACE_SCHEMA_VERSION,
            "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
            "regime": reg,
            "output_tag": output_tag,
            "banks": list(banks_req),
            "expected_models": inv["expected_models_by_regime"][reg],
            "evaluated_models": [],
            "missing_optional_inputs": inv["missing_optional_inputs"],
            "models": {},
        }
        for spec in reg_models:
            mname = spec["name"]
            state_sha = pec.file_sha256(spec["state_path"])
            surv_sha = pec.file_sha256(spec["surv_path"])
            pec.load_fast_rewire_state(base_model, spec["state_path"])
            model_banks: dict[str, Any] = {}
            for bname in banks_req:
                if bname == "recipe_val":
                    bitems = recipe_val_items[reg]
                    bnlls = base_nlls_cache[f"recipe_val:{reg}"]
                    dnlls = dense_nlls_cache.get((reg, "recipe_val"))
                    b_sha = bank_shas[f"recipe_val:{reg}"]
                else:
                    bitems = common_bank_items[bname]
                    bnlls = base_nlls_cache[bname]
                    dnlls = dense_nlls_cache.get((reg, bname))
                    b_sha = bank_shas[bname]
                bt0 = time.time()
                summ, trace = compute_b3_model_bank_attribution(
                    base_model,
                    bitems,
                    tok,
                    spec["survivors"],
                    spec["variants"],
                    bnlls,
                    dnlls,
                    n_bootstrap=n_bootstrap,
                    seed=42,
                )
                # Bind exact cryptographic provenance into every trace
                trace["b3_run_id"] = np.asarray(b3_run_id)
                trace["model_name"] = np.asarray(mname)
                trace["bank_name"] = np.asarray(bname)
                trace["rewire_state_sha256"] = np.asarray(state_sha)
                trace["survivors_sha256"] = np.asarray(surv_sha)
                trace["bank_sha256"] = np.asarray(b_sha)

                summ["wall_sec"] = round(time.time() - bt0, 2)
                summ["bank_sha256"] = b_sha
                summ["rewire_state_sha256"] = state_sha
                summ["survivors_sha256"] = surv_sha
                trace_path = traces_dir / f"{mname}__{bname}.npz"
                np.savez_compressed(trace_path, **trace)
                trace_sha = pec.file_sha256(trace_path)
                if m_traces_dir is not None:
                    pec.mirror_file_bytes(trace_path, m_traces_dir / trace_path.name)
                summ["trace_file"] = str(trace_path.name)
                summ["trace_sha256"] = trace_sha
                manifest_entries.append({
                    "trace_file": str(trace_path.name),
                    "trace_sha256": trace_sha,
                    "trace_schema_version": B3_TRACE_SCHEMA_VERSION,
                    "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
                    "b3_run_id": b3_run_id,
                    "model_name": mname,
                    "bank_name": bname,
                    "rewire_state_sha256": state_sha,
                    "survivors_sha256": surv_sha,
                    "bank_sha256": b_sha,
                    "survivor_ids": [str(x) for x in trace["survivor_ids"].tolist()],
                })
                model_banks[bname] = summ
                print(
                    f"[B3] {mname:28s} | {bname:20s} | k={summ['n_survivors']:2d} v={summ['n_variants']:2d} "
                    f"| tok={summ['n_tokens']:5d} cap={summ['n_capped_items']:3d} "
                    f"| dCE_s={summ['baseline']['delta_ce_intact']:.5f} | {summ['wall_sec']:.1f}s",
                    flush=True,
                )
            m_entry = {
                "regime": reg,
                "kind": spec["kind"],
                "seed": spec["seed"],
                "n_survivors": len(spec["survivors"]),
                "rewire_state_sha256": state_sha,
                "survivors_sha256": surv_sha,
                "banks": model_banks,
            }
            reg_out["models"][mname] = m_entry
            reg_out["evaluated_models"].append(mname)
            all_models_report[mname] = m_entry

        if set(reg_out["evaluated_models"]) != set(reg_out["expected_models"]):
            raise RuntimeError(
                f"B3 inventory mismatch for {reg}: expected={reg_out['expected_models']} vs evaluated={reg_out['evaluated_models']}"
            )
        reg_json = rdir / "causal" / f"b3_loss_attribution{tag_suffix}.json"
        m_reg_json = (mrdir / "causal" / reg_json.name) if mrdir is not None else None
        staged_reg_reports.append((reg, reg_json, m_reg_json, reg_out))

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    if set(all_models_report.keys()) != set(inv["expected_models"]):
        raise RuntimeError(
            f"B3 global inventory mismatch: expected={inv['expected_models']} vs evaluated={sorted(all_models_report.keys())}"
        )

    # Publish all reports + trace manifest only AFTER every requested model succeeds
    manifest_out = {
        "trace_schema_version": B3_TRACE_SCHEMA_VERSION,
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "b3_run_id": b3_run_id,
        "output_tag": output_tag,
        "traces": manifest_entries,
    }
    manifest_path = traces_dir / "traces_manifest.json"
    pdc.write_json_atomic(manifest_path, manifest_out)
    if m_traces_dir is not None:
        pec.mirror_file_bytes(manifest_path, m_traces_dir / "traces_manifest.json")

    for _, reg_json, m_reg_json, reg_out in staged_reg_reports:
        pdc.write_json_atomic(reg_json, reg_out)
        if m_reg_json is not None:
            pec.mirror_file_bytes(reg_json, m_reg_json)

    cross = build_cross_regime_shared_comparison(
        all_models_report,
        common_banks=[b for b in banks_req if b != "recipe_val"],
    )
    master = {
        "stage": "phase_e_b3_cross_regime_v2",
        "complete": True,
        "b3_run_id": b3_run_id,
        "trace_schema_version": B3_TRACE_SCHEMA_VERSION,
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "output_tag": output_tag,
        "regimes": list(regimes),
        "seeds": [int(s) for s in seeds],
        "banks": list(banks_req),
        "include_random_controls": list(include_random_controls),
        "expected_models": inv["expected_models"],
        "evaluated_models": sorted(all_models_report.keys()),
        "missing_optional_inputs": inv["missing_optional_inputs"],
        "total_wall_sec": round(time.time() - t0, 2),
        "cross_regime_shared_comparison": cross,
        "models": all_models_report,
    }
    master_path = work_root / "analysis" / f"b3_cross_regime_summary{tag_suffix}.json"
    pdc.write_json_atomic(master_path, master)
    if mirror_root is not None:
        pec.mirror_file_bytes(master_path, mirror_root / "analysis" / master_path.name)
    print(f"[DONE B3] master={master_path} | total={master['total_wall_sec']:.1f}s", flush=True)
    return master


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E B3: Per-edit & group role/decile CE attribution")
    ap.add_argument("--regimes", default="gold,k2,hard_rft", help="Comma-separated regimes")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--banks", default="recipe_val,gsm8k_base_rollout,math500_base_rollout")
    ap.add_argument("--include-random-controls", default="", help="Comma-separated Gold LNM masks (e.g. m5,m6,m7)")
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--val-max-items", type=int, default=200, help="0 for full val set")
    ap.add_argument("--common-max-items", type=int, default=128)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--output-tag", type=str, default="")
    ap.add_argument("--allow-missing-dense", action="store_true", help="Explicitly allow omitting Dense NLL baseline")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    banks_req = [b.strip() for b in args.banks.split(",") if b.strip()]
    rnd = [x.strip() for x in args.include_random_controls.split(",") if x.strip()]

    run_b3_loss_attribution(
        regimes=regimes,
        seeds=args.seeds,
        banks_req=banks_req,
        include_random_controls=rnd,
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        work_root=args.work_root,
        mirror_root=args.mirror_root,
        val_max_items=args.val_max_items,
        common_max_items=args.common_max_items,
        n_bootstrap=args.n_bootstrap,
        output_tag=args.output_tag,
        allow_missing_dense=args.allow_missing_dense,
    )

    if args.upload_hf:
        for reg in regimes:
            cdir = args.work_root / reg / "causal"
            if cdir.is_dir():
                pec.upload_folder_to_hf(cdir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{reg}/causal")
        adir = args.work_root / "analysis"
        if adir.is_dir():
            pec.upload_folder_to_hf(adir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/analysis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
