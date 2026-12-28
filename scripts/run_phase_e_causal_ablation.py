#!/usr/bin/env python3
"""Phase E Wave 3: Causal & Activation Deep-Dive (B1 Activation Shifts + B2 Surgical Ablations).

Regime-agnostic script supporting ``gold``, ``k2``, ``hard_rft``, and future ``opsd`` / ``opd``
via ``--regime`` + curated or dynamic neuron groups, fresh-pod mirror auto-restore, per-unit
content-addressed ``complete.json`` sealing, and ``--upload-hf``.

Stages (``--stages b1,b2``):
  - ``b1``: Paired base (``fast_rewire_off``) vs rewired forward passes measuring signed ``Δa``
    and unsigned write magnitude ``‖Δa · w_i‖`` across ``regime_val``, ``gsm8k_base_rollout``,
    and ``math500_base_rollout`` prefixes for every surviving neuron (resolves sign of pretrained
    ``down_proj`` J/R-Lens ``signed_z``).
  - ``b2``: Exact Rank-1 PEFT LoRA row-zeroing ablations (zeroing targeted ``(L, idx)`` rows in
    ``lora_B`` without modifying base weights or ``lora_A``) evaluated via one persistent
    single-BOS vLLM BF16 LoRA engine on GSM8K ``test-1319`` + ``MATH-500`` (including the
    ``gold_in_final_para`` phrasing audit).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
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
from scripts import run_phase_e_vllm_eval as ve  # noqa: E402

# ==============================================================================
# 1. Curated & Dynamic B2 Ablation Presets (verified against survivors.json)
# ==============================================================================

SHARED_ONPOLICY_CORE5: tuple[tuple[int, int], ...] = (
    (27, 5147),
    (29, 5),
    (29, 142),
    (29, 3716),
    (29, 11794),
)

CURATED_B2_PRESETS: dict[tuple[str, int], list[tuple[str, tuple[tuple[int, int], ...]]]] = {
    ("gold", 42): [
        ("ablate_l26_2189", ((26, 2189),)),
        ("ablate_l20_2269", ((20, 2269),)),
        ("ablate_l26_2189_and_l20_2269", ((26, 2189), (20, 2269))),
        ("ablate_l6_newlines", ((6, 3810), (6, 9093))),
        ("ablate_all_4_ood_suspects", ((6, 3810), (6, 9093), (20, 2269), (26, 2189))),
        ("ablate_other_3_non_suspects", ((9, 2879), (15, 7111), (31, 12423))),
    ],
    ("gold", 43): [
        ("ablate_l27_9267", ((27, 9267),)),
        ("ablate_l31_8881", ((31, 8881),)),
        ("ablate_l27_9267_and_l31_8881", ((27, 9267), (31, 8881))),
        ("ablate_early_mid_3", ((6, 11581), (8, 9620), (14, 11141))),
    ],
}


def parse_neuron_spec(spec: str) -> tuple[str, list[tuple[int, int]]]:
    """Parse ``name=L:idx,L:idx`` CLI override into ``(name, [(L, idx), ...])``."""
    if "=" not in spec:
        raise ValueError(f"Invalid --ablate spec {spec!r}; expected 'name=L:idx,L:idx'")
    name, rhs = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty ablation group name in {spec!r}")
    neurons: list[tuple[int, int]] = []
    for part in rhs.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid neuron token {tok!r} in {spec!r}; expected L:idx")
        l_str, i_str = tok.split(":", 1)
        neurons.append((int(l_str.strip()), int(i_str.strip())))
    if not neurons:
        raise ValueError(f"No neurons specified in --ablate {spec!r}")
    return name, sorted(set(neurons))


def _dedup_groups(groups: Sequence[tuple[str, Sequence[tuple[int, int]]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for name, neurons in groups:
        clean = sorted({(int(L), int(idx)) for L, idx in neurons})
        if not clean or name in seen_names:
            continue
        seen_names.add(name)
        out.append({"name": str(name), "neurons": clean})
    return out


def build_b2_ablation_plan(
    regime: str,
    seed: int,
    survivors: Sequence[Mapping[str, Any]],
    *,
    other_seed_survivors: Sequence[Mapping[str, Any]] | None = None,
    plan_mode: str = "preset",
    custom_groups: Mapping[str, Sequence[tuple[int, int]]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic B2 surgical ablation groups for ``(regime, seed)``.

    Supports curated presets for ``gold``, ``hard_rft``, and ``k2``, plus automatic dynamic
    fallback (shared-across-seeds, seed-unique, late vs early/mid, top-4 read-norm LOO) for
    future regimes such as ``opsd`` / ``opd``.
    """
    if plan_mode not in ("preset", "loo", "preset+loo"):
        raise ValueError(f"Invalid plan_mode={plan_mode!r}; expected preset|loo|preset+loo")

    surv_set = {(int(s["layer"]), int(s["idx"])) for s in survivors}
    groups: list[tuple[str, list[tuple[int, int]]]] = []

    if plan_mode in ("preset", "preset+loo"):
        key = (str(regime), int(seed))
        core5_set = set(SHARED_ONPOLICY_CORE5)

        if key in CURATED_B2_PRESETS:
            for gname, gneurons in CURATED_B2_PRESETS[key]:
                missing = [n for n in gneurons if n not in surv_set]
                if missing:
                    raise ValueError(
                        f"Curated group {gname!r} for {regime}/s{seed} is missing expected survivor(s): {missing}"
                    )
                groups.append((gname, list(gneurons)))
        elif key[0] == "gold":
            # Fresh Gold seeds (e.g. s44-s46) fall back cleanly to layer-band groups
            early = sorted(n for n in surv_set if n[0] <= 12)
            mid = sorted(n for n in surv_set if 13 <= n[0] <= 19)
            late = sorted(n for n in surv_set if n[0] >= 20)
            if 0 < len(early) < len(surv_set):
                groups.append(("group_early_l0_12", early))
            if 0 < len(mid) < len(surv_set):
                groups.append(("group_mid_l13_19", mid))
            if 0 < len(late) < len(surv_set):
                groups.append(("group_late_l20_31", late))
        elif str(regime) == "hard_rft":
            missing_core = sorted(core5_set - surv_set)
            if missing_core:
                raise ValueError(
                    f"Curated group 'ablate_shared_core5' for {regime}/s{seed} is missing expected survivor(s): {missing_core}"
                )
            if (30, 1457) not in surv_set:
                raise ValueError(
                    f"Curated group 'ablate_l30_1457' for {regime}/s{seed} is missing expected survivor (30, 1457)"
                )
            l30 = [(30, 1457)]
            core_present = sorted(core5_set)
            non_core = sorted(surv_set - core5_set)
            non_core_ex_l30 = sorted(surv_set - (core5_set | {(30, 1457)}))
            groups.append(("ablate_l30_1457", l30))
            groups.append(("ablate_shared_core5", core_present))
            groups.append(("ablate_l30_1457_and_core5", sorted(set(l30) | set(core_present))))
            if non_core_ex_l30:
                groups.append(("ablate_non_core_except_l30_1457", non_core_ex_l30))
            if non_core:
                groups.append(("ablate_all_non_core", non_core))
        elif str(regime) == "k2":
            missing_core = sorted(core5_set - surv_set)
            if missing_core:
                raise ValueError(
                    f"Curated group 'ablate_shared_core5' for {regime}/s{seed} is missing expected survivor(s): {missing_core}"
                )
            core_present = sorted(core5_set)
            non_core = sorted(surv_set - core5_set)
            l27 = [(27, 5147)]
            l29_core4 = sorted(core5_set - {(27, 5147)})
            groups.append(("ablate_shared_core5", core_present))
            if non_core:
                groups.append(("ablate_all_non_core", non_core))
            groups.append(("ablate_l27_5147", l27))
            groups.append(("ablate_l29_core4", l29_core4))
        else:
            # Dynamic fallback for future regimes (opsd / opd / custom)
            if other_seed_survivors is not None:
                other_set = {(int(s["layer"]), int(s["idx"])) for s in other_seed_survivors}
                shared = sorted(surv_set & other_set)
                unique = sorted(surv_set - other_set)
                if shared and len(shared) < len(surv_set):
                    groups.append(("ablate_shared_across_seeds", shared))
                if unique and len(unique) < len(surv_set):
                    groups.append(("ablate_seed_unique", unique))
            late = sorted(n for n in surv_set if n[0] >= 24)
            early_mid = sorted(n for n in surv_set if n[0] < 24)
            if late and len(late) < len(surv_set):
                groups.append(("ablate_late_l24_plus", late))
            if early_mid and len(early_mid) < len(surv_set):
                groups.append(("ablate_early_mid_lt24", early_mid))
            ranked = sorted(
                survivors,
                key=lambda s: (
                    float(s.get("gate_read_norm", 0.0)) + float(s.get("up_read_norm", 0.0)),
                    float(s.get("v_norm", 0.0)),
                ),
                reverse=True,
            )
            for s in ranked[:4]:
                n_pair = (int(s["layer"]), int(s["idx"]))
                groups.append((f"loo_l{n_pair[0]}_{n_pair[1]}", [n_pair]))

    if plan_mode in ("loo", "preset+loo"):
        for L, idx in sorted(surv_set):
            groups.append((f"loo_l{L}_{idx}", [(L, idx)]))

    if custom_groups:
        for gname, gneurons in custom_groups.items():
            clean = sorted({(int(L), int(idx)) for L, idx in gneurons})
            missing = [n for n in clean if n not in surv_set]
            if missing:
                raise ValueError(
                    f"Custom ablation group {gname!r} for {regime}/s{seed} references non-survivor(s): {missing}"
                )
            groups.append((str(gname), clean))

    plan = _dedup_groups(groups)
    if not plan:
        raise ValueError(f"Empty B2 ablation plan for {regime}/s{seed} (plan_mode={plan_mode!r})")
    return plan


# ==============================================================================
# 2. Stage B1 — Signed Δa & Write Magnitude ‖Δa · w_i‖ Activation Shifts
# ==============================================================================

def _build_lens_lookup(lens_audit_path: Path, sparse_model_key: str) -> dict[tuple[int, int], dict[str, Any]]:
    if not lens_audit_path.is_file():
        return {}
    audit = json.loads(lens_audit_path.read_text(encoding="utf-8"))
    block = (audit.get("sparse_18probe") or {}).get(sparse_model_key) or {}
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for lens_name in ("rlens", "jlens"):
        per_n = (block.get(lens_name) or {}).get("per_neuron") or []
        for row in per_n:
            key = (int(row["layer"]), int(row["idx"]))
            out.setdefault(key, {})[lens_name] = {
                "top_probe": row.get("top_probe"),
                "signed_z": row.get("signed_z"),
                "max_abs_z": row.get("max_abs_z"),
            }
    return out


def _resolve_lens_sign(
    mean_delta_a: float,
    lens_entry: Mapping[str, Any] | None,
    *,
    sign_coherence: float | None = None,
) -> dict[str, Any] | None:
    if not lens_entry:
        return None
    out: dict[str, Any] = {}
    is_mixed = (sign_coherence is not None) and (float(sign_coherence) < 0.5)
    for lens_name in ("rlens", "jlens"):
        sub = lens_entry.get(lens_name)
        if not sub:
            continue
        sz = float(sub.get("signed_z") or 0.0)
        eff = 0.0
        if abs(mean_delta_a) > 1e-12 and abs(sz) > 1e-12:
            eff = math.copysign(1.0, mean_delta_a) * sz
        if eff > 1e-12:
            direction = "mixed_net_promotes" if is_mixed else "promotes"
        elif eff < -1e-12:
            direction = "mixed_net_suppresses" if is_mixed else "suppresses"
        else:
            direction = "neutral"
        out[lens_name] = {
            "top_probe": sub.get("top_probe"),
            "signed_z": sz,
            "max_abs_z": sub.get("max_abs_z"),
            "effective_signed_z": round(eff, 4),
            "direction": direction,
            "sign_coherence": round(float(sign_coherence), 4) if sign_coherence is not None else None,
        }
    return out or None


def _build_b1_unit_cfg(
    *,
    regime: str,
    seed: int,
    rewire_state_sha256: str,
    val_sha256: str,
    gsm8k_base_sha256: str,
    math500_base_sha256: str,
    lens_audit_sha256: str,
    b1_max_items: int,
) -> dict[str, Any]:
    return {
        "stage": "phase_e_wave3_b1_v3",
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "regime": str(regime),
        "seed": int(seed),
        "model_rev": pec.LLAMA31_8B_REV,
        "rewire_state_sha256": str(rewire_state_sha256),
        "val_sha256": str(val_sha256),
        "gsm8k_base_sha256": str(gsm8k_base_sha256),
        "math500_base_sha256": str(math500_base_sha256),
        "lens_audit_sha256": str(lens_audit_sha256),
        "b1_max_items": int(b1_max_items),
    }


def collect_b1_activation_shifts(
    model: Any,
    survivors: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    top_contexts: int = 5,
    context_window: int = 12,
    lens_lookup: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure paired base (``fast_rewire_off``) vs rewired activation shifts ``Δa_i(t)`` and
    write magnitudes ``‖Δa_i(t) · w_i‖`` for every surviving neuron across ``items``.
    """
    import torch

    device = next(model.parameters()).device
    mods = pec.fast_rewire_modules(model)
    mod_by_layer = {int(m.layer): m for m in mods}

    surv_list = sorted(survivors, key=lambda r: (int(r["layer"]), int(r["idx"])))
    if not surv_list:
        return {"n_items": 0, "n_answer_tokens": 0, "neurons": []}

    by_layer: dict[int, list[tuple[int, int]]] = {}
    for col_idx, s in enumerate(surv_list):
        by_layer.setdefault(int(s["layer"]), []).append((col_idx, int(s["idx"])))

    idx_tensors = {
        L: torch.tensor([n_idx for _, n_idx in pairs], dtype=torch.long, device=device)
        for L, pairs in by_layer.items()
    }

    v_norms: list[float] = []
    for s in surv_list:
        if "v_norm" in s and s["v_norm"] is not None:
            v_norms.append(float(s["v_norm"]))
        else:
            mod = mod_by_layer[int(s["layer"])]
            with torch.no_grad():
                v_norms.append(float(mod.down_proj.weight[:, int(s["idx"])].detach().float().norm().item()))

    pos_names = tuple(f"decile_{i}" for i in range(10)) + ("final_16_tokens",)
    stats: list[dict[str, Any]] = []
    for s, vn in zip(surv_list, v_norms):
        stats.append({
            "layer": int(s["layer"]),
            "idx": int(s["idx"]),
            "v_norm": float(vn),
            "n_answer_tokens": 0,
            "n_prompt_tokens": 0,
            "sum_base": 0.0,
            "sum_rew": 0.0,
            "sum_delta": 0.0,
            "sum_abs_delta": 0.0,
            "sum_sq_delta": 0.0,
            "n_pos": 0,
            "n_neg": 0,
            "n_active_shift": 0,
            "prompt_sum_delta": 0.0,
            "prompt_sum_abs_delta": 0.0,
            "abs_deltas": [],
            "max_pos_delta": -math.inf,
            "max_neg_delta": math.inf,
            "role_n": {c: 0 for c in pec.EXTENDED_TOKEN_CATEGORIES},
            "role_sum": {c: 0.0 for c in pec.EXTENDED_TOKEN_CATEGORIES},
            "role_abs": {c: 0.0 for c in pec.EXTENDED_TOKEN_CATEGORIES},
            "role_pos": {c: 0 for c in pec.EXTENDED_TOKEN_CATEGORIES},
            "pos_n": {p: 0 for p in pos_names},
            "pos_sum": {p: 0.0 for p in pos_names},
            "pos_abs": {p: 0.0 for p in pos_names},
            "top_pos": [],
            "top_neg": [],
        })

    captured: dict[int, Any] = {}

    def _make_hook(layer_id: int):
        idx_t = idx_tensors[layer_id]

        def _hook(module, inputs, _output):
            gate, up = module.pre_activations(inputs[0])
            captured[layer_id] = (module.act_fn(gate) * up)[0, :, idx_t].detach().float()

        return _hook

    hooks = [mod_by_layer[L].register_forward_hook(_make_hook(L)) for L in by_layer]
    prev_gates = [m.gate for m in mods]
    pec.set_fast_rewire_gate(model, None)
    was_training = model.training
    model.eval()

    n_items_used = 0
    total_ans_tokens = 0

    try:
        with torch.inference_mode():
            for it in items:
                input_ids = [int(x) for x in it["input_ids"]]
                T = len(input_ids)
                p_len = int(it["prompt_tokens"])
                if T <= p_len or p_len < 1:
                    continue
                x_in = torch.tensor([input_ids], dtype=torch.long, device=device)

                captured.clear()
                with pec.fast_rewire_off(model):
                    _ = model(input_ids=x_in, use_cache=False)
                base_acts = {L: captured[L].clone() for L in by_layer}

                captured.clear()
                _ = model(input_ids=x_in, use_cache=False)
                rew_acts = {L: captured[L] for L in by_layer}

                resp_ids = input_ids[p_len:]
                resp_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in resp_ids]
                ext_cats = pec.classify_extended_response_tokens(
                    resp_ids,
                    resp_strs,
                    gold_str=it.get("gold"),
                    answer_format=str(it.get("answer_format", "gsm8k_numeric")),
                    special_ids=pec.LLAMA3_SPECIAL_IDS,
                )
                n_ans = len(resp_ids)
                if n_ans != len(ext_cats):
                    raise AssertionError(f"Answer token length mismatch: {n_ans} vs {len(ext_cats)}")

                n_items_used += 1
                total_ans_tokens += n_ans
                item_id = str(it.get("id", n_items_used - 1))

                # Precompute position deciles & final_16 mask over answer slice [0..n_ans-1]
                dec_idxs = np.array([min(9, int((t * 10) // max(n_ans, 1))) for t in range(n_ans)], dtype=np.int64)
                tail16_start = max(0, n_ans - 16)
                role_indices: dict[str, np.ndarray] = {}
                for c in pec.EXTENDED_TOKEN_CATEGORIES:
                    idxs_c = np.nonzero([ec == c for ec in ext_cats])[0]
                    if idxs_c.size > 0:
                        role_indices[c] = idxs_c

                for L, pairs in by_layer.items():
                    base_L = base_acts[L][: T - 1].cpu().numpy().astype(np.float64)
                    rew_L = rew_acts[L][: T - 1].cpu().numpy().astype(np.float64)
                    delta_full = rew_L - base_L
                    delta_prompt = delta_full[: p_len - 1]
                    delta_ans_all = delta_full[p_len - 1 : T - 1]
                    base_ans_all = base_L[p_len - 1 : T - 1]
                    rew_ans_all = rew_L[p_len - 1 : T - 1]
                    if delta_ans_all.shape[0] != n_ans:
                        raise AssertionError(
                            f"Alignment mismatch on {item_id} L{L}: {delta_ans_all.shape[0]} vs {n_ans}"
                        )

                    for local_k, (global_col, _) in enumerate(pairs):
                        st = stats[global_col]
                        vn = st["v_norm"]
                        da = delta_ans_all[:, local_k]
                        ba = base_ans_all[:, local_k]
                        ra = rew_ans_all[:, local_k]
                        abs_da = np.abs(da)

                        st["n_answer_tokens"] += n_ans
                        st["sum_base"] += float(np.sum(ba))
                        st["sum_rew"] += float(np.sum(ra))
                        st["sum_delta"] += float(np.sum(da))
                        st["sum_abs_delta"] += float(np.sum(abs_da))
                        st["sum_sq_delta"] += float(np.sum(da * da))
                        st["n_pos"] += int(np.sum(da > 1e-6))
                        st["n_neg"] += int(np.sum(da < -1e-6))
                        st["n_active_shift"] += int(np.sum(abs_da > 1e-3))
                        st["abs_deltas"].append(abs_da.astype(np.float32))
                        dmax = float(np.max(da))
                        dmin = float(np.min(da))
                        if dmax > st["max_pos_delta"]:
                            st["max_pos_delta"] = dmax
                        if dmin < st["max_neg_delta"]:
                            st["max_neg_delta"] = dmin

                        if delta_prompt.shape[0] > 0:
                            dp = delta_prompt[:, local_k]
                            st["n_prompt_tokens"] += int(dp.size)
                            st["prompt_sum_delta"] += float(np.sum(dp))
                            st["prompt_sum_abs_delta"] += float(np.sum(np.abs(dp)))

                        for c, idxs_c in role_indices.items():
                            dc = da[idxs_c]
                            st["role_n"][c] += int(dc.size)
                            st["role_sum"][c] += float(np.sum(dc))
                            st["role_abs"][c] += float(np.sum(np.abs(dc)))
                            st["role_pos"][c] += int(np.sum(dc > 1e-6))

                        for di in range(10):
                            mask_d = dec_idxs == di
                            if np.any(mask_d):
                                dd = da[mask_d]
                                pname = f"decile_{di}"
                                st["pos_n"][pname] += int(dd.size)
                                st["pos_sum"][pname] += float(np.sum(dd))
                                st["pos_abs"][pname] += float(np.sum(np.abs(dd)))
                        dt16 = da[tail16_start:]
                        if dt16.size > 0:
                            st["pos_n"]["final_16_tokens"] += int(dt16.size)
                            st["pos_sum"]["final_16_tokens"] += float(np.sum(dt16))
                            st["pos_abs"]["final_16_tokens"] += float(np.sum(np.abs(dt16)))

                        # Top positive & negative firing contexts on answer tokens
                        if top_contexts > 0:
                            loc_max = int(np.argmax(da))
                            loc_min = int(np.argmin(da))
                            for is_pos, loc_i in ((True, loc_max), (False, loc_min)):
                                val = float(da[loc_i])
                                score = val if is_pos else -val
                                heap = st["top_pos"] if is_pos else st["top_neg"]
                                if len(heap) < top_contexts or score > heap[0][0]:
                                    t_abs = (p_len - 1) + loc_i
                                    lo = max(0, t_abs - context_window)
                                    hi = min(T, t_abs + 4)
                                    left_txt = tokenizer.decode(input_ids[lo : t_abs + 1], skip_special_tokens=False)
                                    right_txt = tokenizer.decode(input_ids[t_abs + 1 : hi], skip_special_tokens=False)
                                    entry = (
                                        score,
                                        item_id,
                                        loc_i,
                                        ext_cats[loc_i],
                                        val,
                                        abs(val) * vn,
                                        f"{left_txt} ▶ {right_txt}",
                                    )
                                    if len(heap) < top_contexts:
                                        heapq.heappush(heap, entry)
                                    else:
                                        heapq.heapreplace(heap, entry)
    finally:
        for h in hooks:
            h.remove()
        for m, g in zip(mods, prev_gates):
            m.gate = g
        if was_training:
            model.train()

    neurons_out: list[dict[str, Any]] = []
    for st in stats:
        na = max(st["n_answer_tokens"], 1)
        np_tok = max(st["n_prompt_tokens"], 1)
        vn = st["v_norm"]
        mean_delta = st["sum_delta"] / na
        mean_abs = st["sum_abs_delta"] / na
        rms_delta = math.sqrt(st["sum_sq_delta"] / na)
        mean_signed_write = mean_delta * vn
        mean_write_norm = mean_abs * vn
        rms_write_norm = rms_delta * vn
        sign_coherence = abs(mean_delta) / max(mean_abs, 1e-12)
        if mean_delta > 1e-12:
            dom_sign = "+"
        elif mean_delta < -1e-12:
            dom_sign = "-"
        else:
            dom_sign = "0"

        all_abs = np.concatenate(st["abs_deltas"]) if st["abs_deltas"] else np.zeros((0,), dtype=np.float32)
        p95_abs = float(np.percentile(all_abs, 95)) if all_abs.size else 0.0
        p99_abs = float(np.percentile(all_abs, 99)) if all_abs.size else 0.0

        by_role: dict[str, Any] = {}
        for c in pec.EXTENDED_TOKEN_CATEGORIES:
            cn = st["role_n"][c]
            if cn > 0:
                c_abs = st["role_abs"][c] / cn
                by_role[c] = {
                    "n_tokens": int(cn),
                    "mean_delta_a": round(st["role_sum"][c] / cn, 6),
                    "mean_abs_delta_a": round(c_abs, 6),
                    "mean_write_norm": round(c_abs * vn, 6),
                    "frac_pos": round(st["role_pos"][c] / cn, 4),
                }
            else:
                by_role[c] = {
                    "n_tokens": 0,
                    "mean_delta_a": 0.0,
                    "mean_abs_delta_a": 0.0,
                    "mean_write_norm": 0.0,
                    "frac_pos": 0.0,
                }

        by_position: dict[str, Any] = {}
        for p in pos_names:
            pn = st["pos_n"][p]
            if pn > 0:
                p_abs = st["pos_abs"][p] / pn
                by_position[p] = {
                    "n_tokens": int(pn),
                    "mean_delta_a": round(st["pos_sum"][p] / pn, 6),
                    "mean_write_norm": round(p_abs * vn, 6),
                }
            else:
                by_position[p] = {"n_tokens": 0, "mean_delta_a": 0.0, "mean_write_norm": 0.0}

        top_pos = [
            {
                "item_id": eid,
                "ans_pos": int(epos),
                "role": erole,
                "delta_a": round(eval_d, 6),
                "write_norm": round(ewn, 6),
                "context": ectx,
            }
            for _, eid, epos, erole, eval_d, ewn, ectx in sorted(st["top_pos"], key=lambda x: -x[0])
        ]
        top_neg = [
            {
                "item_id": eid,
                "ans_pos": int(epos),
                "role": erole,
                "delta_a": round(eval_d, 6),
                "write_norm": round(ewn, 6),
                "context": ectx,
            }
            for _, eid, epos, erole, eval_d, ewn, ectx in sorted(st["top_neg"], key=lambda x: -x[0])
        ]

        lens_entry = lens_lookup.get((st["layer"], st["idx"])) if lens_lookup else None
        neurons_out.append({
            "layer": st["layer"],
            "idx": st["idx"],
            "label": f"L{st['layer']} #{st['idx']}",
            "v_norm": round(vn, 6),
            "n_answer_tokens": int(st["n_answer_tokens"]),
            "n_prompt_tokens": int(st["n_prompt_tokens"]),
            "mean_base_a": round(st["sum_base"] / na, 6),
            "mean_rew_a": round(st["sum_rew"] / na, 6),
            "mean_delta_a": round(mean_delta, 6),
            "mean_abs_delta_a": round(mean_abs, 6),
            "rms_delta_a": round(rms_delta, 6),
            "mean_signed_write": round(mean_signed_write, 6),
            "mean_write_norm": round(mean_write_norm, 6),
            "rms_write_norm": round(rms_write_norm, 6),
            "p95_abs_delta_a": round(p95_abs, 6),
            "p99_abs_delta_a": round(p99_abs, 6),
            "max_pos_delta_a": round(st["max_pos_delta"] if math.isfinite(st["max_pos_delta"]) else 0.0, 6),
            "max_neg_delta_a": round(st["max_neg_delta"] if math.isfinite(st["max_neg_delta"]) else 0.0, 6),
            "frac_pos_delta_a": round(st["n_pos"] / na, 4),
            "frac_neg_delta_a": round(st["n_neg"] / na, 4),
            "frac_active_shift": round(st["n_active_shift"] / na, 4),
            "dominant_sign": dom_sign,
            "sign_coherence": round(sign_coherence, 4),
            "prompt_mean_delta_a": round(st["prompt_sum_delta"] / np_tok, 6) if st["n_prompt_tokens"] else 0.0,
            "prompt_mean_write_norm": round((st["prompt_sum_abs_delta"] / np_tok) * vn, 6) if st["n_prompt_tokens"] else 0.0,
            "by_role": by_role,
            "by_position": by_position,
            "top_pos_contexts": top_pos,
            "top_neg_contexts": top_neg,
            "lens_sign_resolution": _resolve_lens_sign(mean_delta, lens_entry, sign_coherence=sign_coherence),
        })

    return {
        "n_items": int(n_items_used),
        "n_answer_tokens": int(total_ans_tokens),
        "neurons": neurons_out,
    }


def _compute_bank_ratios(banks_result: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    g_bank = banks_result.get("gsm8k_base_rollout")
    m_bank = banks_result.get("math500_base_rollout")
    if not g_bank or not m_bank:
        return {}
    g_map = {(n["layer"], n["idx"]): n for n in g_bank.get("neurons", [])}
    out: dict[str, Any] = {}
    for mn in m_bank.get("neurons", []):
        key = (mn["layer"], mn["idx"])
        gn = g_map.get(key)
        if not gn:
            continue
        gw = float(gn["mean_write_norm"])
        mw = float(mn["mean_write_norm"])
        gd = float(gn["mean_delta_a"])
        md = float(mn["mean_delta_a"])
        out[f"L{key[0]}#{key[1]}"] = {
            "gsm8k_mean_delta_a": gd,
            "math500_mean_delta_a": md,
            "gsm8k_mean_write_norm": gw,
            "math500_mean_write_norm": mw,
            "math500_vs_gsm8k_write_ratio": round(mw / gw, 4) if gw > 1e-12 else None,
            "math500_vs_gsm8k_signed_delta_ratio": round(md / gd, 4) if abs(gd) > 1e-12 else None,
        }
    return out


def run_b1_activations(
    *,
    regime: str,
    seeds: Sequence[int],
    model_dir: Path,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    b1_max_items: int = 128,
    skip_math500: bool = False,
    allow_missing_rollouts: bool = False,
    output_tag: str = "",
) -> dict[str, Any]:
    """Run Stage B1 across requested seeds with per-seed ``complete.json`` sealing & mirror restore."""
    rdir = work_root / regime
    mrdir = mirror_root / regime if mirror_root else None
    causal_dir = rdir / "causal"
    tag_suffix = f"_{output_tag}" if output_tag else ""
    b1_root = causal_dir / f"b1_activations{tag_suffix}"
    m_b1_root = (mrdir / "causal" / f"b1_activations{tag_suffix}") if mrdir else None

    resolved_data_dir = pec.ensure_regime_data_files_from_mirror(
        regime, data_dir, work_root, mirror_root, splits=("val",)
    )
    if mirror_root is not None:
        pec.ensure_file_present_from_mirror(data_dir / "gsm8k_test1319.jsonl", mirror_root / "data" / "gsm8k_test1319.jsonl")
        if not skip_math500:
            pec.ensure_file_present_from_mirror(data_dir / "math500_test.jsonl", mirror_root / "data" / "math500_test.jsonl")
        for src_reg in (regime, "gold", "scout"):
            for bench_dir in ("eval_test1319", "eval_math500"):
                pec.ensure_unit_present_from_mirror(
                    work_root / src_reg / bench_dir / "base",
                    mirror_root / src_reg / bench_dir / "base",
                    required_rel_files=("responses.jsonl",),
                )
        pec.ensure_file_present_from_mirror(
            rdir / "analysis" / "lens_subspace_audit.json",
            mrdir / "analysis" / "lens_subspace_audit.json" if mrdir else None,
        )

    for s in seeds:
        pec.ensure_unit_present_from_mirror(
            rdir / f"sparse_{regime}_s{s}",
            (mrdir / f"sparse_{regime}_s{s}") if mrdir else None,
            required_rel_files=("rewire_state.safetensors", "survivors.json"),
        )

    val_path = resolved_data_dir / f"{regime}_val.jsonl"
    if not val_path.is_file():
        raise FileNotFoundError(f"Missing required val JSONL for B1: {val_path}")
    val_sha = pec.file_sha256(val_path)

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
    gsm_prompts = data_dir / "gsm8k_test1319.jsonl"
    m500_prompts = data_dir / "math500_test.jsonl"
    if not allow_missing_rollouts:
        if gsm_resp is None or not gsm_prompts.is_file():
            raise FileNotFoundError(
                f"B1 requires GSM8K base rollout responses and prompts (resp={gsm_resp}, prompts={gsm_prompts}). "
                "Pass --allow-missing-rollouts only for debugging."
            )
        if not skip_math500 and (m500_resp is None or not m500_prompts.is_file()):
            raise FileNotFoundError(
                f"B1 requires MATH-500 base rollout responses and prompts (resp={m500_resp}, prompts={m500_prompts}). "
                "Pass --skip-math500 or --allow-missing-rollouts only if intentionally omitting MATH-500."
            )

    gsm_sha = pec.file_sha256(gsm_resp) if gsm_resp else "missing"
    m500_sha = pec.file_sha256(m500_resp) if (m500_resp and not skip_math500) else ("skipped" if skip_math500 else "missing")
    lens_audit_path = rdir / "analysis" / "lens_subspace_audit.json"
    lens_audit_sha = pec.file_sha256(lens_audit_path) if lens_audit_path.is_file() else "missing"

    seed_meta: dict[int, dict[str, Any]] = {}
    pending_seeds: list[int] = []
    for s in seeds:
        sdir = rdir / f"sparse_{regime}_s{s}"
        state_path = sdir / "rewire_state.safetensors"
        surv_path = sdir / "survivors.json"
        if not state_path.is_file() or not surv_path.is_file():
            raise FileNotFoundError(f"Missing sparse state/survivors for {regime}/s{s}: {sdir}")
        unit_name = f"{regime}_sparse_s{s}"
        cfg = _build_b1_unit_cfg(
            regime=regime,
            seed=int(s),
            rewire_state_sha256=pec.file_sha256(state_path),
            val_sha256=val_sha,
            gsm8k_base_sha256=gsm_sha,
            math500_base_sha256=m500_sha,
            lens_audit_sha256=lens_audit_sha,
            b1_max_items=b1_max_items,
        )
        id_sha = pec.compute_identity_sha256(cfg)
        unit_dir = b1_root / unit_name
        m_unit_dir = (m_b1_root / unit_name) if m_b1_root else None
        seed_meta[int(s)] = {
            "unit_name": unit_name,
            "state_path": state_path,
            "surv_path": surv_path,
            "unit_dir": unit_dir,
            "m_unit_dir": m_unit_dir,
            "cfg": cfg,
            "id_sha": id_sha,
        }
        if not pec.restore_from_mirror_if_needed(unit_dir, m_unit_dir, expected_identity_sha256=id_sha):
            pending_seeds.append(int(s))

    if pending_seeds:
        import gc
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        pec.ensure_base_model_present(model_dir)
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        banks: dict[str, list[dict[str, Any]]] = {}
        val_items = pdc.load_items_or_sequences(val_path)
        val_items.sort(key=lambda r: str(r.get("id", "")))
        banks["regime_val"] = val_items[: int(b1_max_items)]

        if gsm_resp is not None and gsm_prompts.exists():
            b_gsm = an._join_responses_with_prompts(gsm_resp, gsm_prompts, tok, max_items=b1_max_items)
            if b_gsm:
                banks["gsm8k_base_rollout"] = b_gsm
        if not skip_math500 and m500_resp is not None and m500_prompts.exists():
            b_m500 = an._join_responses_with_prompts(m500_resp, m500_prompts, tok, max_items=b1_max_items)
            if b_m500:
                banks["math500_base_rollout"] = b_m500

        print(
            f"[wave3:b1:{regime}] Loading Llama-3.1-8B BF16 + SDPA for seeds={pending_seeds}, banks={list(banks.keys())} ...",
            flush=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to("cuda")
        pec.install_fast_rewire(model, rank=1, seed=42)
        pec.set_fast_rewire_gate(model, None)

        for s in pending_seeds:
            meta = seed_meta[s]
            unit_dir = meta["unit_dir"]
            pec.invalidate_unit_completion(unit_dir)
            unit_dir.mkdir(parents=True, exist_ok=True)

            pec.load_fast_rewire_state(model, meta["state_path"])
            survivors = json.loads(meta["surv_path"].read_text(encoding="utf-8"))
            lens_lookup = _build_lens_lookup(lens_audit_path, meta["unit_name"])

            t0 = time.time()
            banks_out: dict[str, Any] = {}
            for bname, b_items in banks.items():
                banks_out[bname] = collect_b1_activation_shifts(
                    model, survivors, b_items, tok, lens_lookup=lens_lookup
                )
            wall = time.time() - t0
            summary = {
                "identity_sha256": meta["id_sha"],
                "regime": regime,
                "seed": int(s),
                "model": meta["unit_name"],
                "n_survivors": len(survivors),
                "b1_max_items": int(b1_max_items),
                "lens_audit_sha256": lens_audit_sha,
                "attribution_note": "whole_model_rewired_minus_base_includes_upstream_layers",
                "wall_sec": round(wall, 2),
                "banks": banks_out,
                "math500_vs_gsm8k_ratios": _compute_bank_ratios(banks_out),
            }
            pdc.write_json_atomic(unit_dir / "config.json", meta["cfg"])
            pdc.write_json_atomic(unit_dir / "summary.json", summary)
            pec.mark_unit_complete(
                unit_dir,
                identity_sha256=meta["id_sha"],
                payload={"n_survivors": len(survivors), "banks": sorted(banks_out.keys())},
            )
            if meta["m_unit_dir"] is not None:
                pec.mirror_dir_bytes(unit_dir, meta["m_unit_dir"])
            print(f"  [wave3:b1:{regime}] DONE {meta['unit_name']} ({len(survivors)}n, {wall:.1f}s)", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[wave3:b1:{regime}] All seeds {list(seeds)} already complete (SKIP).", flush=True)

    by_seed: dict[str, Any] = {}
    for s in seeds:
        meta = seed_meta[int(s)]
        by_seed[meta["unit_name"]] = json.loads((meta["unit_dir"] / "summary.json").read_text(encoding="utf-8"))

    out = {
        "stage": "phase_e_wave3_b1_v3",
        "rollout_join_version": an.ROLLOUT_JOIN_VERSION,
        "complete": True,
        "regime": regime,
        "seeds": [int(s) for s in seeds],
        "b1_max_items": int(b1_max_items),
        "attribution_note": "whole_model_rewired_minus_base_includes_upstream_layers",
        "lens_audit_sha256": lens_audit_sha,
        "models": by_seed,
    }
    out_path = causal_dir / f"b1_activation_shifts{tag_suffix}.json"
    pdc.write_json_atomic(out_path, out)
    if mrdir is not None:
        pec.mirror_file_bytes(out_path, mrdir / "causal" / out_path.name)
    return out


# ==============================================================================
# 3. Stage B2 — Exact Ablated Rank-1 LoRAs + Single-BOS vLLM Evaluation
# ==============================================================================

def compute_vllm_max_model_len(gsm8k_max_tokens: int, math500_max_tokens: int) -> int:
    """Ensure vLLM ``max_model_len`` fits prompt + max generation budget with >=1024-token headroom."""
    return max(2560, int(max(int(gsm8k_max_tokens), int(math500_max_tokens))) + 1024)


def compute_repeat_variability(
    repeat_records: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Summarize empirical decoding variability (mean, std, range in pp, pairwise exact agreement)."""
    out: dict[str, Any] = {}
    for base_name, reps in sorted(repeat_records.items()):
        if not reps:
            continue
        accs = [100.0 * float(r["acc"]) for r in reps]
        maps = [r.get("ok_map") or {} for r in reps]
        pair_agrees: list[float] = []
        for i in range(len(maps)):
            for j in range(i + 1, len(maps)):
                qids = sorted(set(maps[i].keys()) & set(maps[j].keys()))
                if qids:
                    agree = sum(1 for q in qids if maps[i][q] == maps[j][q]) / float(len(qids))
                    pair_agrees.append(agree)
        out[str(base_name)] = {
            "n_repeats": len(reps),
            "acc_pct_per_repeat": [round(x, 4) for x in accs],
            "mean_acc_pct": round(float(np.mean(accs)), 4),
            "std_acc_pp": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 4),
            "range_acc_pp": round(float(max(accs) - min(accs)), 4),
            "mean_pairwise_exact_agree": round(float(np.mean(pair_agrees)), 6) if pair_agrees else None,
        }
    return out


def _eval_identity_sha256(
    name: str,
    lora_sha: str,
    bench: str,
    data_sha: str,
    max_tok: int,
    *,
    repeat_idx: int | None = None,
) -> str:
    """Exact identity hash matching ``run_phase_e_vllm_eval._model_id`` so verified evals are reused."""
    payload: dict[str, Any] = {
        "stage": f"phase_e_vllm_eval_{bench}_v2_single_bos",
        "model_rev": pec.LLAMA31_8B_REV,
        "name": name,
        "lora_sha256": lora_sha,
        "data_sha256": data_sha,
        "max_tokens": int(max_tok),
        "prompt_template_sha256": pec.EXPECTED_PROMPT_TEMPLATE_SHA256,
    }
    if repeat_idx is not None:
        payload["repeat_idx"] = int(repeat_idx)
    return pec.compute_identity_sha256(payload)


def _paired_binary_comparison(
    ref_map: Mapping[str, int],
    var_map: Mapping[str, int],
) -> dict[str, Any]:
    qids = sorted(set(ref_map.keys()) & set(var_map.keys()))
    fixes = sum(1 for q in qids if ref_map[q] == 0 and var_map[q] == 1)
    regs = sum(1 for q in qids if ref_map[q] == 1 and var_map[q] == 0)
    return {
        "n_paired": len(qids),
        "fixes": int(fixes),
        "regs": int(regs),
        "net_flips": int(fixes - regs),
        "p_mcnemar_two_sided": round(pec.exact_mcnemar_two_sided(fixes, regs), 6),
    }


def _find_or_prepare_reference_eval(
    *,
    name: str,
    lora_sha: str,
    bench_subdir: str,
    id_sha: str,
    required_n: int,
    work_root: Path,
    mirror_root: Path | None,
    candidate_regimes: Sequence[str],
    fallback_dir: Path,
) -> Path | None:
    for reg in candidate_regimes:
        local_d = work_root / reg / bench_subdir / name
        mirror_d = (mirror_root / reg / bench_subdir / name) if mirror_root else None
        if pec.restore_from_mirror_if_needed(local_d, mirror_d, expected_identity_sha256=id_sha, required_n=required_n):
            return local_d
    if pec.is_unit_complete(fallback_dir, expected_identity_sha256=id_sha, required_n=required_n):
        return fallback_dir
    return None


def _summarize_gsm8k_unit(unit_dir: Path) -> dict[str, Any]:
    summ = json.loads((unit_dir / "summary.json").read_text(encoding="utf-8"))
    recs = pdc.load_items_or_sequences(unit_dir / "responses.jsonl")
    phrasing = summ.get("phrasing_audit")
    if phrasing is None or "per_item_gold_in_final_sentence" not in phrasing:
        phrasing = pec.compute_gsm8k_phrasing_audit(recs)
    tm_map = {str(r["id"]): int(bool(r.get("true_math_correct", False))) for r in recs}
    sent_map = {k: int(bool(v)) for k, v in phrasing["per_item_gold_in_final_sentence"].items()}
    return {
        "summary": {
            "n": summ["n"],
            "true_math_correct": summ["true_math_correct"],
            "true_math_acc": summ["true_math_acc"],
            "v3_acc": summ["v3_acc"],
            "tokens_mean": summ["tokens_mean"],
            "capped": summ["capped"],
            "v3_ok_tm_miss_count": len(summ.get("v3_ok_tm_miss_ids", [])),
            "phrasing_audit": {k: v for k, v in phrasing.items() if k != "per_item_gold_in_final_sentence"},
        },
        "tm_map": tm_map,
        "sent_map": sent_map,
    }


def _compute_b2_variant_comparison(
    *,
    base_g: Mapping[str, Any],
    unab_g: Mapping[str, Any],
    var_g: Mapping[str, Any],
    base_m: Mapping[str, Any] | None = None,
    unab_m: Mapping[str, Any] | None = None,
    var_m: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact paired McNemar stats vs BOTH unablated and base for one ablated variant."""
    cmp_tm_u = _paired_binary_comparison(unab_g["tm_map"], var_g["tm_map"])
    cmp_tm_b = _paired_binary_comparison(base_g["tm_map"], var_g["tm_map"])
    cmp_sent_u = _paired_binary_comparison(unab_g["sent_map"], var_g["sent_map"])
    cmp_sent_b = _paired_binary_comparison(base_g["sent_map"], var_g["sent_map"])

    v_ph = var_g["summary"]["phrasing_audit"]
    u_ph = unab_g["summary"]["phrasing_audit"]
    out: dict[str, Any] = {
        "gsm8k": {
            **var_g["summary"],
            "delta_tm_pp_vs_unablated": round(100.0 * (var_g["summary"]["true_math_acc"] - unab_g["summary"]["true_math_acc"]), 4),
            "delta_tm_pp_vs_base": round(100.0 * (var_g["summary"]["true_math_acc"] - base_g["summary"]["true_math_acc"]), 4),
            "fixes_vs_unablated": cmp_tm_u["fixes"],
            "regs_vs_unablated": cmp_tm_u["regs"],
            "p_mcnemar_two_sided_vs_unablated": cmp_tm_u["p_mcnemar_two_sided"],
            "fixes_vs_base": cmp_tm_b["fixes"],
            "regs_vs_base": cmp_tm_b["regs"],
            "p_mcnemar_two_sided_vs_base": cmp_tm_b["p_mcnemar_two_sided"],
            "delta_gold_in_final_sentence_pp_vs_unablated": round(
                100.0 * (v_ph["gold_in_final_sentence_acc"] - u_ph["gold_in_final_sentence_acc"]),
                4,
            ),
            "delta_wrong_with_gold_in_final_sentence_count": int(
                v_ph["wrong_with_gold_in_final_sentence_count"] - u_ph["wrong_with_gold_in_final_sentence_count"]
            ),
            "p_mcnemar_gold_in_final_sentence_two_sided_vs_unablated": cmp_sent_u["p_mcnemar_two_sided"],
            "p_mcnemar_gold_in_final_sentence_two_sided_vs_base": cmp_sent_b["p_mcnemar_two_sided"],
            "delta_blank_lines_mean_vs_unablated": round(
                float(v_ph["blank_lines_mean"]) - float(u_ph["blank_lines_mean"]), 4
            ),
            "delta_frac_with_blank_line_vs_unablated": round(
                float(v_ph["frac_with_blank_line"]) - float(u_ph["frac_with_blank_line"]), 4
            ),
            "delta_tokens_vs_unablated": round(var_g["summary"]["tokens_mean"] - unab_g["summary"]["tokens_mean"], 2),
            "delta_capped_vs_unablated": int(var_g["summary"]["capped"] - unab_g["summary"]["capped"]),
        }
    }
    if var_m is not None and unab_m is not None and base_m is not None:
        cmp_m_u = _paired_binary_comparison(unab_m["ok_map"], var_m["ok_map"])
        cmp_m_b = _paired_binary_comparison(base_m["ok_map"], var_m["ok_map"])
        by_lvl_delta = {}
        for lvl, info in var_m["summary"]["by_level"].items():
            u_info = unab_m["summary"]["by_level"].get(lvl)
            if u_info is not None:
                by_lvl_delta[lvl] = round(100.0 * (info["acc"] - u_info["acc"]), 2)
        out["math500"] = {
            **var_m["summary"],
            "delta_acc_pp_vs_unablated": round(100.0 * (var_m["summary"]["acc"] - unab_m["summary"]["acc"]), 4),
            "delta_acc_pp_vs_base": round(100.0 * (var_m["summary"]["acc"] - base_m["summary"]["acc"]), 4),
            "fixes_vs_unablated": cmp_m_u["fixes"],
            "regs_vs_unablated": cmp_m_u["regs"],
            "p_mcnemar_two_sided_vs_unablated": cmp_m_u["p_mcnemar_two_sided"],
            "fixes_vs_base": cmp_m_b["fixes"],
            "regs_vs_base": cmp_m_b["regs"],
            "p_mcnemar_two_sided_vs_base": cmp_m_b["p_mcnemar_two_sided"],
            "delta_tokens_vs_unablated": round(var_m["summary"]["tokens_mean"] - unab_m["summary"]["tokens_mean"], 2),
            "delta_capped_vs_unablated": int(var_m["summary"]["capped"] - unab_m["summary"]["capped"]),
            "by_level_delta_pp_vs_unablated": by_lvl_delta,
        }
    return out


def _summarize_math500_unit(unit_dir: Path) -> dict[str, Any]:
    summ = json.loads((unit_dir / "summary.json").read_text(encoding="utf-8"))
    recs = pdc.load_items_or_sequences(unit_dir / "responses.jsonl")
    ok_map = {str(r["id"]): int(bool(r.get("correct", False))) for r in recs}
    return {
        "summary": {
            "n": summ["n"],
            "correct": summ["correct"],
            "acc": summ["acc"],
            "tokens_mean": summ["tokens_mean"],
            "capped": summ["capped"],
            "by_level": summ.get("by_level", {}),
        },
        "ok_map": ok_map,
    }


def run_b2_surgical_ablations(
    *,
    regime: str,
    seeds: Sequence[int],
    model_dir: Path,
    data_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    plan_mode: str = "preset",
    custom_groups: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    only_groups: Sequence[str] | None = None,
    gsm8k_max_tokens: int = 1024,
    math500_max_tokens: int = 1536,
    skip_math500: bool = False,
    output_tag: str = "",
    n_repeats: int = 1,
    gpu_memory_utilization: float = 0.90,
) -> dict[str, Any]:
    """Export exact ablated Rank-1 PEFT LoRAs and evaluate via one persistent vLLM engine."""
    if int(n_repeats) < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
    n_rep = int(n_repeats)
    tag_suffix = f"_{output_tag}" if output_tag else ""
    only_set = {str(g).strip() for g in only_groups if str(g).strip()} if only_groups else None

    rdir = work_root / regime
    mrdir = mirror_root / regime if mirror_root else None
    causal_dir = rdir / "causal"
    b2_root = causal_dir / f"b2_ablations{tag_suffix}"
    adapters_root = b2_root / "adapters"
    eval_g_root = b2_root / "eval_test1319"
    eval_m_root = b2_root / "eval_math500"
    m_b2_root = (mrdir / "causal" / f"b2_ablations{tag_suffix}") if mrdir else None

    gsm8k_path = data_dir / "gsm8k_test1319.jsonl"
    math500_path = data_dir / "math500_test.jsonl"
    if mirror_root is not None:
        pec.ensure_file_present_from_mirror(gsm8k_path, mirror_root / "data" / "gsm8k_test1319.jsonl")
        if not skip_math500:
            pec.ensure_file_present_from_mirror(math500_path, mirror_root / "data" / "math500_test.jsonl")

    gsm8k_items = pdc.load_items_or_sequences(gsm8k_path)
    if not skip_math500 and not math500_path.is_file():
        raise FileNotFoundError(
            f"Missing required MATH-500 dataset for B2: {math500_path}. "
            "Pass --skip-math500 only if intentionally omitting MATH-500."
        )
    math500_items = pdc.load_items_or_sequences(math500_path) if not skip_math500 else []
    gsm8k_sha = pec.file_sha256(gsm8k_path)
    math500_sha = pec.file_sha256(math500_path) if math500_items else None

    survivors_by_seed: dict[int, list[dict[str, Any]]] = {}
    lora_dirs_by_seed: dict[int, Path] = {}
    for s in seeds:
        pec.ensure_unit_present_from_mirror(
            rdir / f"sparse_{regime}_s{s}",
            (mrdir / f"sparse_{regime}_s{s}") if mrdir else None,
            required_rel_files=("lora_export/adapter_model.safetensors", "survivors.json"),
        )
        sdir = rdir / f"sparse_{regime}_s{s}"
        survivors_by_seed[int(s)] = json.loads((sdir / "survivors.json").read_text(encoding="utf-8"))
        lora_dirs_by_seed[int(s)] = sdir / "lora_export"

    # Build specs: base + unablated sparse seeds + every exported ablated LoRA variant
    specs: list[dict[str, Any]] = []
    base_gid = _eval_identity_sha256("base", "base_none", "gsm8k", gsm8k_sha, gsm8k_max_tokens)
    base_mid = _eval_identity_sha256("base", "base_none", "math500", str(math500_sha), math500_max_tokens) if math500_items else None

    base_g_dir = _find_or_prepare_reference_eval(
        name="base", lora_sha="base_none", bench_subdir="eval_test1319", id_sha=base_gid,
        required_n=len(gsm8k_items), work_root=work_root, mirror_root=mirror_root,
        candidate_regimes=(regime, "gold", "scout"), fallback_dir=eval_g_root / "base",
    )
    base_m_dir = None
    if math500_items and base_mid is not None:
        base_m_dir = _find_or_prepare_reference_eval(
            name="base", lora_sha="base_none", bench_subdir="eval_math500", id_sha=base_mid,
            required_n=len(math500_items), work_root=work_root, mirror_root=mirror_root,
            candidate_regimes=(regime, "gold", "scout"), fallback_dir=eval_m_root / "base",
        )
    specs.append({
        "name": "base",
        "kind": "base",
        "seed": None,
        "lora_dir": None,
        "lora_sha": "base_none",
        "gid": base_gid,
        "mid": base_mid,
        "g_dir": base_g_dir or (eval_g_root / "base"),
        "m_dir": base_m_dir or (eval_m_root / "base"),
        "m_g_dir": (m_b2_root / "eval_test1319" / "base") if m_b2_root else None,
        "m_m_dir": (m_b2_root / "eval_math500" / "base") if m_b2_root else None,
    })

    variants_by_seed: dict[int, list[dict[str, Any]]] = {}
    for s in seeds:
        s_int = int(s)
        other_surv = None
        if len(seeds) >= 2:
            other_s = next((int(x) for x in seeds if int(x) != s_int), None)
            if other_s is not None:
                other_surv = survivors_by_seed[other_s]

        unab_name = f"{regime}_sparse_s{s_int}"
        unab_lora = lora_dirs_by_seed[s_int]
        unab_sha = pec.dir_safetensors_sha256(unab_lora)
        unab_gid = _eval_identity_sha256(unab_name, unab_sha, "gsm8k", gsm8k_sha, gsm8k_max_tokens)
        unab_mid = _eval_identity_sha256(unab_name, unab_sha, "math500", str(math500_sha), math500_max_tokens) if math500_items else None
        unab_g_dir = _find_or_prepare_reference_eval(
            name=unab_name, lora_sha=unab_sha, bench_subdir="eval_test1319", id_sha=unab_gid,
            required_n=len(gsm8k_items), work_root=work_root, mirror_root=mirror_root,
            candidate_regimes=(regime,), fallback_dir=eval_g_root / unab_name,
        )
        unab_m_dir = None
        if math500_items and unab_mid is not None:
            unab_m_dir = _find_or_prepare_reference_eval(
                name=unab_name, lora_sha=unab_sha, bench_subdir="eval_math500", id_sha=unab_mid,
                required_n=len(math500_items), work_root=work_root, mirror_root=mirror_root,
                candidate_regimes=(regime,), fallback_dir=eval_m_root / unab_name,
            )
        if n_rep == 1:
            specs.append({
                "name": unab_name,
                "base_name": unab_name,
                "repeat_idx": None,
                "kind": "unablated",
                "seed": s_int,
                "lora_dir": unab_lora,
                "lora_sha": unab_sha,
                "gid": unab_gid,
                "mid": unab_mid,
                "g_dir": unab_g_dir or (eval_g_root / unab_name),
                "m_dir": unab_m_dir or (eval_m_root / unab_name),
                "m_g_dir": (m_b2_root / "eval_test1319" / unab_name) if m_b2_root else None,
                "m_m_dir": (m_b2_root / "eval_math500" / unab_name) if m_b2_root else None,
            })
        else:
            for rep_i in range(n_rep):
                rname = f"{unab_name}__rep{rep_i}"
                r_gid = _eval_identity_sha256(unab_name, unab_sha, "gsm8k", gsm8k_sha, gsm8k_max_tokens, repeat_idx=rep_i)
                r_mid = (
                    _eval_identity_sha256(unab_name, unab_sha, "math500", str(math500_sha), math500_max_tokens, repeat_idx=rep_i)
                    if math500_items else None
                )
                specs.append({
                    "name": rname,
                    "base_name": unab_name,
                    "repeat_idx": rep_i,
                    "kind": "unablated_repeat" if rep_i > 0 else "unablated",
                    "seed": s_int,
                    "lora_dir": unab_lora,
                    "lora_sha": unab_sha,
                    "gid": r_gid,
                    "mid": r_mid,
                    "g_dir": eval_g_root / rname,
                    "m_dir": eval_m_root / rname,
                    "m_g_dir": (m_b2_root / "eval_test1319" / rname) if m_b2_root else None,
                    "m_m_dir": (m_b2_root / "eval_math500" / rname) if m_b2_root else None,
                })

        plan = build_b2_ablation_plan(
            regime, s_int, survivors_by_seed[s_int],
            other_seed_survivors=other_surv,
            plan_mode=plan_mode,
            custom_groups=custom_groups,
        )
        if only_set is not None:
            plan = [g for g in plan if str(g["name"]) in only_set]
        variants_by_seed[s_int] = []
        for grp in plan:
            vname = f"{unab_name}__{grp['name']}"
            v_adapter_dir = adapters_root / vname
            manifest = pec.export_ablated_peft_lora(
                unab_lora, v_adapter_dir, grp["neurons"], strict_active=True
            )
            if m_b2_root is not None:
                pec.mirror_dir_bytes(v_adapter_dir, m_b2_root / "adapters" / vname)
            v_sha = manifest["ablated_lora_sha256"]
            if n_rep == 1:
                v_gid = _eval_identity_sha256(vname, v_sha, "gsm8k", gsm8k_sha, gsm8k_max_tokens)
                v_mid = _eval_identity_sha256(vname, v_sha, "math500", str(math500_sha), math500_max_tokens) if math500_items else None
                specs.append({
                    "name": vname,
                    "base_name": vname,
                    "repeat_idx": None,
                    "group_name": grp["name"],
                    "kind": "ablated",
                    "seed": s_int,
                    "ablate_neurons": grp["neurons"],
                    "manifest": manifest,
                    "lora_dir": v_adapter_dir,
                    "lora_sha": v_sha,
                    "gid": v_gid,
                    "mid": v_mid,
                    "g_dir": eval_g_root / vname,
                    "m_dir": eval_m_root / vname,
                    "m_g_dir": (m_b2_root / "eval_test1319" / vname) if m_b2_root else None,
                    "m_m_dir": (m_b2_root / "eval_math500" / vname) if m_b2_root else None,
                })
                variants_by_seed[s_int].append(specs[-1])
            else:
                for rep_i in range(n_rep):
                    rname = f"{vname}__rep{rep_i}"
                    v_gid = _eval_identity_sha256(vname, v_sha, "gsm8k", gsm8k_sha, gsm8k_max_tokens, repeat_idx=rep_i)
                    v_mid = (
                        _eval_identity_sha256(vname, v_sha, "math500", str(math500_sha), math500_max_tokens, repeat_idx=rep_i)
                        if math500_items else None
                    )
                    specs.append({
                        "name": rname,
                        "base_name": vname,
                        "repeat_idx": rep_i,
                        "group_name": grp["name"],
                        "kind": "ablated_repeat" if rep_i > 0 else "ablated",
                        "seed": s_int,
                        "ablate_neurons": grp["neurons"],
                        "manifest": manifest,
                        "lora_dir": v_adapter_dir,
                        "lora_sha": v_sha,
                        "gid": v_gid,
                        "mid": v_mid,
                        "g_dir": eval_g_root / rname,
                        "m_dir": eval_m_root / rname,
                        "m_g_dir": (m_b2_root / "eval_test1319" / rname) if m_b2_root else None,
                        "m_m_dir": (m_b2_root / "eval_math500" / rname) if m_b2_root else None,
                    })
                    if rep_i == 0:
                        variants_by_seed[s_int].append(specs[-1])

    # Determine pending evals before spinning up vLLM
    pending_any = False
    for sp in specs:
        g_done = pec.restore_from_mirror_if_needed(
            sp["g_dir"], sp["m_g_dir"], expected_identity_sha256=sp["gid"], required_n=len(gsm8k_items)
        )
        m_done = True
        if math500_items and sp["mid"] is not None:
            m_done = pec.restore_from_mirror_if_needed(
                sp["m_dir"], sp["m_m_dir"], expected_identity_sha256=sp["mid"], required_n=len(math500_items)
            )
        sp["_g_done"] = g_done
        sp["_m_done"] = m_done
        if not (g_done and m_done):
            pending_any = True

    llm = None
    LoRARequest = None
    tokenizer = None
    if pending_any:
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest as _LoRARequest

        pec.ensure_base_model_present(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        LoRARequest = _LoRARequest
        vllm_max_model_len = compute_vllm_max_model_len(gsm8k_max_tokens, math500_max_tokens)
        print(
            f"[wave3:b2:{regime}] Initializing persistent vLLM BF16 LoRA engine for {len(specs)} variants "
            f"(max_model_len={vllm_max_model_len}, gsm={gsm8k_max_tokens}, math={math500_max_tokens}, reps={n_rep}) ...",
            flush=True,
        )
        llm = LLM(
            model=str(model_dir),
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=8,
            max_model_len=vllm_max_model_len,
            gpu_memory_utilization=float(gpu_memory_utilization),
        )

    for idx, sp in enumerate(specs, start=1):
        name = sp["name"]
        lora_req = (
            LoRARequest(name, idx, str(sp["lora_dir"]))
            if (LoRARequest is not None and sp["lora_dir"] is not None)
            else None
        )

        # GSM8K test-1319
        if sp["_g_done"]:
            s_prev = json.loads((sp["g_dir"] / "summary.json").read_text(encoding="utf-8"))
            print(f"  [{idx}/{len(specs)}] SKIP gsm8k:{name:44s} | TM={100*s_prev['true_math_acc']:6.2f}%", flush=True)
        else:
            gdir = sp["g_dir"]
            pec.invalidate_unit_completion(gdir)
            gdir.mkdir(parents=True, exist_ok=True)
            recs, agg, wall = ve._eval_gsm8k_vllm(
                llm, gsm8k_items, lora_request=lora_req, max_tokens=gsm8k_max_tokens, tokenizer=tokenizer
            )
            per_item_map = {r["id"]: r for r in agg["per_item"]}
            for r in recs:
                pi = per_item_map[r["id"]]
                r["v3_correct"] = pi["v3_correct"]
                r["true_math_correct"] = pi["true_math_correct"]
                r["tm_rule"] = pi["tm_rule"]
            phrasing = pec.compute_gsm8k_phrasing_audit(recs)
            miss_ids = agg.get("v3_ok_tm_miss_ids", [])
            collapsed_flag = bool(agg["tokens_mean"] <= 10.0)
            if len(miss_ids) > 5:
                print(f"  [WARN] {name}: v3_ok_tm_miss={len(miss_ids)} > 5 (continuing ablation sweep)", flush=True)
            if collapsed_flag:
                print(f"  [WARN] {name}: collapsed tokens_mean={agg['tokens_mean']:.2f} (continuing ablation sweep)", flush=True)

            pdc.write_jsonl_atomic(gdir / "responses.jsonl", recs)
            summary_full = dict(agg)
            summary_full.update({
                "name": name,
                "kind": sp["kind"],
                "identity_sha256": sp["gid"],
                "lora_sha256": sp["lora_sha"],
                "wall_sec": round(wall, 2),
                "collapsed_flag": collapsed_flag,
                "phrasing_audit": phrasing,
            })
            cfg_out = {
                "name": name,
                "kind": sp["kind"],
                "model_rev": pec.LLAMA31_8B_REV,
                "lora_dir": str(sp["lora_dir"]) if sp["lora_dir"] else None,
                "lora_sha256": sp["lora_sha"],
                "data_sha256": gsm8k_sha,
                "max_tokens": int(gsm8k_max_tokens),
                "prompt_template_sha256": pec.EXPECTED_PROMPT_TEMPLATE_SHA256,
                "identity_sha256": sp["gid"],
            }
            pdc.write_json_atomic(gdir / "config.json", cfg_out)
            pdc.write_json_atomic(gdir / "summary.json", summary_full)
            pec.mark_unit_complete(
                gdir,
                identity_sha256=sp["gid"],
                payload={"n": len(recs), "true_math_acc": summary_full["true_math_acc"]},
            )
            if sp["m_g_dir"] is not None:
                pec.mirror_dir_bytes(gdir, sp["m_g_dir"])
            print(
                f"  [{idx}/{len(specs)}] gsm8k:{name:44s} | TM={100*summary_full['true_math_acc']:6.2f}% | "
                f"sent={100*phrasing['gold_in_final_sentence_acc']:6.2f}% | bl={phrasing['blank_lines_mean']:.2f} | "
                f"len={summary_full['tokens_mean']:5.1f} | cap={summary_full['capped']:3d} | {wall:.1f}s",
                flush=True,
            )

        # MATH-500 OOD
        if math500_items and sp["mid"] is not None:
            if sp["_m_done"]:
                m_prev = json.loads((sp["m_dir"] / "summary.json").read_text(encoding="utf-8"))
                print(f"  [{idx}/{len(specs)}] SKIP math500:{name:42s} | acc={100*m_prev['acc']:6.2f}%", flush=True)
            else:
                mdir = sp["m_dir"]
                pec.invalidate_unit_completion(mdir)
                mdir.mkdir(parents=True, exist_ok=True)
                mrecs, msum, mwall = ve._eval_math500_vllm(
                    llm, math500_items, lora_request=lora_req, max_tokens=math500_max_tokens, tokenizer=tokenizer
                )
                msum.update({"name": name, "kind": sp["kind"], "identity_sha256": sp["mid"], "lora_sha256": sp["lora_sha"]})
                mcfg = {
                    "name": name,
                    "benchmark": "math500",
                    "kind": sp["kind"],
                    "model_rev": pec.LLAMA31_8B_REV,
                    "lora_dir": str(sp["lora_dir"]) if sp["lora_dir"] else None,
                    "lora_sha256": sp["lora_sha"],
                    "data_sha256": math500_sha,
                    "max_tokens": int(math500_max_tokens),
                    "prompt_template_sha256": pec.EXPECTED_PROMPT_TEMPLATE_SHA256,
                    "identity_sha256": sp["mid"],
                }
                pdc.write_json_atomic(mdir / "config.json", mcfg)
                pdc.write_jsonl_atomic(mdir / "responses.jsonl", mrecs)
                pdc.write_json_atomic(mdir / "summary.json", msum)
                pec.mark_unit_complete(mdir, identity_sha256=sp["mid"], payload={"n": len(mrecs), "acc": msum["acc"]})
                if sp["m_m_dir"] is not None:
                    pec.mirror_dir_bytes(mdir, sp["m_m_dir"])
                print(
                    f"  [{idx}/{len(specs)}] math500:{name:42s} | acc={100*msum['acc']:6.2f}% | "
                    f"len={msum['tokens_mean']:5.1f} | cap={msum['capped']:3d} | {mwall:.1f}s",
                    flush=True,
                )

    if llm is not None:
        del llm

    # Aggregate results with exact paired deltas vs unablated AND base + BH-FDR q-values
    spec_by_name = {sp["name"]: sp for sp in specs}
    base_g = _summarize_gsm8k_unit(spec_by_name["base"]["g_dir"])
    base_m = _summarize_math500_unit(spec_by_name["base"]["m_dir"]) if math500_items else None

    seeds_report: dict[str, Any] = {}
    all_p_refs: list[tuple[dict[str, Any], str, float]] = []
    for s in seeds:
        s_int = int(s)
        unab_name = f"{regime}_sparse_s{s_int}"
        unab_key = f"{unab_name}__rep0" if n_rep > 1 else unab_name
        unab_g = _summarize_gsm8k_unit(spec_by_name[unab_key]["g_dir"])
        unab_m = _summarize_math500_unit(spec_by_name[unab_key]["m_dir"]) if math500_items else None

        var_entries: list[dict[str, Any]] = []
        for vsp in variants_by_seed[s_int]:
            vg = _summarize_gsm8k_unit(vsp["g_dir"])
            vm = _summarize_math500_unit(vsp["m_dir"]) if math500_items else None
            comp = _compute_b2_variant_comparison(
                base_g=base_g, unab_g=unab_g, var_g=vg, base_m=base_m, unab_m=unab_m, var_m=vm
            )
            entry: dict[str, Any] = {
                "name": vsp["name"],
                "group_name": vsp["group_name"],
                "ablated_neurons": [[L, idx] for L, idx in vsp["ablate_neurons"]],
                "n_ablated": len(vsp["ablate_neurons"]),
                "ablation_manifest": vsp["manifest"],
                **comp,
            }
            all_p_refs.append((entry["gsm8k"], "bh_fdr_q_vs_unablated", float(entry["gsm8k"]["p_mcnemar_two_sided_vs_unablated"])))
            all_p_refs.append((entry["gsm8k"], "bh_fdr_q_gold_in_final_sentence_vs_unablated", float(entry["gsm8k"]["p_mcnemar_gold_in_final_sentence_two_sided_vs_unablated"])))
            if "math500" in entry:
                all_p_refs.append((entry["math500"], "bh_fdr_q_vs_unablated", float(entry["math500"]["p_mcnemar_two_sided_vs_unablated"])))
            var_entries.append(entry)

        seeds_report[unab_name] = {
            "seed": s_int,
            "n_survivors": len(survivors_by_seed[s_int]),
            "unablated": {
                "gsm8k": unab_g["summary"],
                **({"math500": unab_m["summary"]} if unab_m is not None else {}),
            },
            "variants": var_entries,
        }

    if all_p_refs:
        qvals = pec.benjamini_hochberg([p for _, _, p in all_p_refs])
        for (target_dict, qkey, _), qv in zip(all_p_refs, qvals):
            target_dict[qkey] = qv

    repeat_variability: dict[str, Any] = {}
    if n_rep > 1:
        g_by_base: dict[str, list[dict[str, Any]]] = {}
        m_by_base: dict[str, list[dict[str, Any]]] = {}
        for sp in specs:
            if sp.get("repeat_idx") is None:
                continue
            bname = str(sp.get("base_name", sp["name"]))
            gs = _summarize_gsm8k_unit(sp["g_dir"])
            g_by_base.setdefault(bname, []).append({"acc": gs["summary"]["true_math_acc"], "ok_map": gs["tm_map"]})
            if math500_items:
                ms = _summarize_math500_unit(sp["m_dir"])
                m_by_base.setdefault(bname, []).append({"acc": ms["summary"]["acc"], "ok_map": ms["ok_map"]})
        repeat_variability = {
            "gsm8k": compute_repeat_variability(g_by_base),
            **({"math500": compute_repeat_variability(m_by_base)} if m_by_base else {}),
        }

    out = {
        "stage": "phase_e_wave3_b2_v2",
        "complete": True,
        "regime": regime,
        "plan_mode": plan_mode,
        "output_tag": output_tag,
        "gsm8k_max_tokens": int(gsm8k_max_tokens),
        "math500_max_tokens": int(math500_max_tokens),
        "n_repeats": n_rep,
        "seeds": [int(s) for s in seeds],
        "n_hypothesis_tests": len(all_p_refs),
        "base": {
            "gsm8k": base_g["summary"],
            **({"math500": base_m["summary"]} if base_m is not None else {}),
        },
        **({"repeat_variability": repeat_variability} if repeat_variability else {}),
        "models": seeds_report,
    }
    out_path = causal_dir / f"b2_causal_ablations{tag_suffix}.json"
    pdc.write_json_atomic(out_path, out)
    if mrdir is not None:
        pec.mirror_file_bytes(out_path, mrdir / "causal" / out_path.name)
    return out


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E Wave 3: B1 Activation Shifts + B2 Surgical Causal Ablations")
    ap.add_argument("--regime", choices=pec.PHASE_E_TRAIN_REGIMES, required=True)
    ap.add_argument("--stages", default="b1,b2", help="Comma-separated stages: b1,b2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--plan-mode", choices=("preset", "loo", "preset+loo"), default="preset")
    ap.add_argument("--ablation-spec-json", type=Path, default=None, help="Optional JSON mapping group_name -> [[L, idx], ...]")
    ap.add_argument("--ablate", action="append", default=[], help="Optional inline group: name=L:idx,L:idx")
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--b1-max-items", type=int, default=128)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=1024)
    ap.add_argument("--math500-max-tokens", type=int, default=1536)
    ap.add_argument("--output-tag", type=str, default="", help="Optional output suffix to avoid overwriting existing Wave 3 outputs")
    ap.add_argument("--only-groups", type=str, default="", help="Optional comma-separated group names to evaluate")
    ap.add_argument("--n-repeats", type=int, default=1, help="Number of decoding repeats per variant (>1 measures empirical BF16 noise floor)")
    ap.add_argument("--skip-math500", action="store_true")
    ap.add_argument("--allow-missing-rollouts", action="store_true", help="Debug only: allow B1 to run without rollout prefix banks")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--override-k2-gate", action="store_true")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    if pec.get_regime_spec(args.regime)["gate_file"] is not None:
        pec.assert_regime_gate_allows_full(
            args.regime, args.work_root, args.mirror_root, override_gate=args.override_k2_gate
        )

    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    unknown = stages - {"b1", "b2"}
    if unknown:
        raise ValueError(f"Unknown --stages entries: {sorted(unknown)}; expected subset of b1,b2")

    custom_groups: dict[str, list[tuple[int, int]]] = {}
    if args.ablation_spec_json is not None:
        raw_spec = json.loads(args.ablation_spec_json.read_text(encoding="utf-8"))
        for gname, gneurons in raw_spec.items():
            custom_groups[str(gname)] = [(int(pair[0]), int(pair[1])) for pair in gneurons]
    for spec_str in args.ablate:
        gname, gneurons = parse_neuron_spec(spec_str)
        custom_groups[gname] = gneurons

    only_groups = [g.strip() for g in args.only_groups.split(",") if g.strip()] if args.only_groups else None

    if "b1" in stages:
        run_b1_activations(
            regime=args.regime,
            seeds=args.seeds,
            model_dir=args.model_dir,
            data_dir=args.data_dir,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            b1_max_items=args.b1_max_items,
            skip_math500=args.skip_math500,
            allow_missing_rollouts=args.allow_missing_rollouts,
            output_tag=args.output_tag,
        )
    if "b2" in stages:
        run_b2_surgical_ablations(
            regime=args.regime,
            seeds=args.seeds,
            model_dir=args.model_dir,
            data_dir=args.data_dir,
            work_root=args.work_root,
            mirror_root=args.mirror_root,
            plan_mode=args.plan_mode,
            custom_groups=custom_groups or None,
            only_groups=only_groups,
            gsm8k_max_tokens=args.gsm8k_max_tokens,
            math500_max_tokens=args.math500_max_tokens,
            skip_math500=args.skip_math500,
            output_tag=args.output_tag,
            n_repeats=args.n_repeats,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

    if args.upload_hf:
        causal_dir = args.work_root / args.regime / "causal"
        if causal_dir.is_dir():
            pec.upload_folder_to_hf(causal_dir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/{args.regime}/causal")
    print(f"[DONE wave3_causal:{args.regime}] stages={sorted(stages)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
