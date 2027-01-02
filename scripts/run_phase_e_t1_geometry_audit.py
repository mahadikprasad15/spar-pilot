#!/usr/bin/env python3
"""Phase E Priority 2: T1 Write Geometry & Active-Write W(t) Audit.

Closes all static and active geometry checks for P2.2 / P2.4 / P3.2:
  1. Raw-norm AND unit-normalized static write SVD (PR, SV1/SV2 energy, per-neuron loadings).
  2. Residual subspace overlap O/C after removing shared neuron IDs (both subset A\\B vs B\\A
     AND projecting out span(A ∩ B)).
  3. Cross-objective SV1 cosines (full sets, minus CORE5, minus Hard-RFT L30 #1457).
  4. Signed read-update alignment cos(Δg_i, Δu_i) within runs + cross-regime read cosines
     cos(Δg_k2, Δg_hrft) and cos(Δu_k2, Δu_hrft) on shared CORE5 neurons.
  5. Activation-weighted write PR for W(t) = sum_i Δa_i(t) d_i from B3 .npz traces (overall
     and per token role, uncentered and centered, in raw / J-Lens / R-Lens spaces).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import phase_e_common as pec  # noqa: E402

CORE5: frozenset[tuple[int, int]] = frozenset({
    (27, 5147),
    (29, 5),
    (29, 142),
    (29, 3716),
    (29, 11794),
})


# ==============================================================================
# 1. Pure Unit-Testable Geometry Functions
# ==============================================================================

def _svd_summary_with_loadings(
    mat: np.ndarray,
    neurons: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute SVD spectrum, PR, and per-neuron loadings on top-3 singular directions."""
    if mat.shape[0] == 0:
        return {
            "n_neurons": 0,
            "singular_values": [],
            "explained_variance_ratio": [],
            "participation_ratio": 0.0,
            "top1_energy": 0.0,
            "top2_energy": 0.0,
            "neuron_loadings": [],
        }
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    e = s ** 2
    tot_e = float(np.sum(e))
    evr = (e / max(tot_e, 1e-24)) if tot_e > 1e-24 else np.zeros_like(e)
    pr = float((tot_e ** 2) / max(float(np.sum(e ** 2)), 1e-36)) if tot_e > 1e-24 else 0.0
    k = min(int(top_k), len(s))
    n_load = min(3, len(s))
    row_norms_sq = np.sum(mat ** 2, axis=1)

    loadings: list[dict[str, Any]] = []
    for i, item in enumerate(neurons):
        rec: dict[str, Any] = {
            "layer": int(item["layer"]),
            "idx": int(item["idx"]),
            "col_norm": round(float(np.sqrt(max(row_norms_sq[i], 0.0))), 6),
        }
        for c in range(n_load):
            # Signed projection coeff = u[i, c] * s[c]; energy share of SV_{c+1} = u[i, c]^2
            rec[f"sv{c+1}_energy_share"] = round(float(u[i, c] ** 2), 6)
            rec[f"sv{c+1}_cos_sq"] = round(
                float((u[i, c] * s[c]) ** 2 / max(row_norms_sq[i], 1e-24)), 6
            ) if row_norms_sq[i] > 1e-24 else 0.0
        loadings.append(rec)

    return {
        "n_neurons": int(mat.shape[0]),
        "vectors": vt[:k],
        "singular_values": [round(float(x), 6) for x in s[:k]],
        "explained_variance_ratio": [round(float(x), 6) for x in evr[:k]],
        "participation_ratio": round(pr, 4),
        "top1_energy": round(float(evr[0]), 6) if len(evr) else 0.0,
        "top2_energy": round(float(np.sum(evr[:2])), 6) if len(evr) else 0.0,
        "neuron_loadings": loadings,
    }


def compute_unit_normalized_write_svd(
    survivors: Sequence[Mapping[str, Any]],
    down_by_layer: Mapping[int, Any],
    *,
    j_by_layer: Mapping[int, Any] | None = None,
    final_layer: int = pec.LLAMA31_8B_FINAL_LAYER,
    top_k: int = 5,
    preconverted: bool = False,
) -> dict[str, Any]:
    """Compute both raw-norm and unit-normalized write-space SVD + per-neuron loadings."""
    mat = pec._gather_transported_vectors(
        survivors, down_by_layer, j_by_layer, final_layer=final_layer, preconverted=preconverted
    )
    raw = _svd_summary_with_loadings(mat, survivors, top_k=top_k)
    if mat.shape[0] > 0:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat_unit = mat / np.maximum(norms, 1e-12)
    else:
        mat_unit = mat
    unit = _svd_summary_with_loadings(mat_unit, survivors, top_k=top_k)
    return {"raw": raw, "unit_normalized": unit}


def compute_residual_subspace_overlap(
    surv_a: Sequence[Mapping[str, Any]],
    surv_b: Sequence[Mapping[str, Any]],
    down_by_layer: Mapping[int, Any],
    *,
    j_by_layer: Mapping[int, Any] | None = None,
    final_layer: int = pec.LLAMA31_8B_FINAL_LAYER,
    preconverted: bool = False,
) -> dict[str, Any]:
    """Report full overlap O/C, exact shared-ID floor, and residual overlap after removing shared IDs."""
    set_a = {(int(x["layer"]), int(x["idx"])) for x in surv_a}
    set_b = {(int(x["layer"]), int(x["idx"])) for x in surv_b}
    shared_ids = sorted(set_a & set_b)
    only_a = [x for x in surv_a if (int(x["layer"]), int(x["idx"])) not in set_b]
    only_b = [x for x in surv_b if (int(x["layer"]), int(x["idx"])) not in set_a]
    shared_items = [x for x in surv_a if (int(x["layer"]), int(x["idx"])) in set_b]

    full = pec.compute_subspace_coverage_and_overlap(
        surv_a, surv_b, down_by_layer, j_by_layer=j_by_layer, final_layer=final_layer, preconverted=preconverted
    )
    min_n = min(len(set_a), len(set_b))
    shared_floor = float(len(shared_ids) / max(min_n, 1)) if min_n else 0.0

    # 1. Direct non-shared subsets A\B vs B\A
    non_shared = pec.compute_subspace_coverage_and_overlap(
        only_a, only_b, down_by_layer, j_by_layer=j_by_layer, final_layer=final_layer, preconverted=preconverted
    )

    # 2. Project out span(A ∩ B) from both non-shared subsets
    def _overlap_orth(ma: np.ndarray, mb: np.ndarray) -> dict[str, Any]:
        if ma.shape[0] == 0 or mb.shape[0] == 0:
            return {"overlap_O": 0.0, "coverage_C_b_from_a": 0.0, "cos_theta1": 0.0}
        qa, ra = np.linalg.qr(ma.T, mode="reduced")
        qb, rb = np.linalg.qr(mb.T, mode="reduced")
        qa = qa[:, np.abs(np.diag(ra)) > 1e-10]
        qb = qb[:, np.abs(np.diag(rb)) > 1e-10]
        if qa.shape[1] == 0 or qb.shape[1] == 0:
            return {"overlap_O": 0.0, "coverage_C_b_from_a": 0.0, "cos_theta1": 0.0}
        sv = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)
        proj = qa @ (qa.T @ mb.T)
        cov = float(np.sum(proj ** 2) / max(float(np.sum(mb ** 2)), 1e-12))
        return {
            "overlap_O": round(float(np.mean(sv ** 2)), 6),
            "coverage_C_b_from_a": round(cov, 6),
            "cos_theta1": round(float(sv[0]), 6),
        }

    ma_only = pec._gather_transported_vectors(
        only_a, down_by_layer, j_by_layer, final_layer=final_layer, preconverted=preconverted
    )
    mb_only = pec._gather_transported_vectors(
        only_b, down_by_layer, j_by_layer, final_layer=final_layer, preconverted=preconverted
    )
    if shared_items and ma_only.shape[0] > 0 and mb_only.shape[0] > 0:
        m_sh = pec._gather_transported_vectors(
            shared_items, down_by_layer, j_by_layer, final_layer=final_layer, preconverted=preconverted
        )
        qs, rs = np.linalg.qr(m_sh.T, mode="reduced")
        qs = qs[:, np.abs(np.diag(rs)) > 1e-10]
        if qs.shape[1] > 0:
            ma_orth = ma_only - (ma_only @ qs) @ qs.T
            mb_orth = mb_only - (mb_only @ qs) @ qs.T
        else:
            ma_orth, mb_orth = ma_only, mb_only
    else:
        ma_orth, mb_orth = ma_only, mb_only

    orth_res = _overlap_orth(ma_orth, mb_orth)
    return {
        "n_a": len(set_a),
        "n_b": len(set_b),
        "n_shared": len(shared_ids),
        "shared_ids": [[L, idx] for L, idx in shared_ids],
        "shared_id_floor_O": round(shared_floor, 6),
        "full": full,
        "non_shared_only": non_shared,
        "orth_to_shared_span": orth_res,
    }


def _strip_vecs(svd_dict: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in svd_dict.items():
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if kk != "vectors"}
        else:
            out[k] = v
    return out


def compute_read_alignment_from_state(
    state_path: Path,
    survivors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute effective read deltas Δg_i, Δu_i and signed cos(Δg_i, Δu_i) from ``rewire_state.safetensors``."""
    from safetensors.torch import load_file

    sd = load_file(str(state_path))
    by_key: dict[str, Any] = {k: v.detach().float().cpu().numpy().astype(np.float64) for k, v in sd.items()}

    def _find_tensor(layer_id: int, part: str, mat: str) -> np.ndarray | None:
        needle = f".layers.{layer_id}."
        suffix = f"rewire_{mat}_{part}"
        for k, arr in by_key.items():
            if needle in k and k.endswith(suffix):
                return arr
        return None

    per_neuron: list[dict[str, Any]] = []
    vectors: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for s in sorted(survivors, key=lambda r: (int(r["layer"]), int(r["idx"]))):
        L, idx = int(s["layer"]), int(s["idx"])
        ag = _find_tensor(L, "gate", "A")
        bg = _find_tensor(L, "gate", "B")
        au = _find_tensor(L, "up", "A")
        bu = _find_tensor(L, "up", "B")
        if ag is None or bg is None or au is None or bu is None:
            continue
        dg = bg[idx] @ ag  # [hidden]
        du = bu[idx] @ au  # [hidden]
        ng = float(np.linalg.norm(dg))
        nu = float(np.linalg.norm(du))
        cos_gu = float(np.dot(dg, du) / max(ng * nu, 1e-12)) if (ng > 1e-12 and nu > 1e-12) else 0.0
        per_neuron.append({
            "layer": L,
            "idx": idx,
            "delta_gate_norm": round(ng, 6),
            "delta_up_norm": round(nu, 6),
            "cos_dg_du": round(cos_gu, 6),
        })
        vectors[(L, idx)] = (dg, du)
    return {"per_neuron": per_neuron, "vectors": vectors}


REQUIRED_TRACE_SCHEMA_VERSION = 2


def _scalar_str(arr: Any) -> str:
    a = np.asarray(arr)
    if a.ndim == 0:
        return str(a.item())
    if a.size == 1:
        return str(a.reshape(-1)[0])
    raise ValueError(f"Expected scalar string array, got shape={a.shape}")


def compute_active_write_pr_from_trace(
    trace_path: Path,
    survivors: Sequence[Mapping[str, Any]],
    down_by_layer: Mapping[int, Any],
    *,
    j_by_layer: Mapping[int, Any] | None = None,
    final_layer: int = pec.LLAMA31_8B_FINAL_LAYER,
    preconverted: bool = False,
    expected_model_name: str | None = None,
    expected_bank_name: str | None = None,
    expected_rewire_state_sha256: str | None = None,
    expected_survivors_sha256: str | None = None,
    expected_b3_run_id: str | None = None,
    expected_bank_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute activation-weighted write PR for ``W(t) = sum_i Δa_i(t) d_i`` with strict trace binding.

    Rejects legacy unbound traces, changed/permuted ``survivor_ids``, and checkpoint/bank hash mismatches
    BEFORE performing any matrix multiplication.
    """
    data = np.load(str(trace_path), allow_pickle=True)
    if "trace_schema_version" not in data.files:
        raise ValueError(f"Trace {trace_path} missing trace_schema_version (legacy unbound trace rejected)")
    schema_v = int(np.asarray(data["trace_schema_version"]).item())
    if schema_v != REQUIRED_TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"Trace {trace_path} has schema_version={schema_v}, expected {REQUIRED_TRACE_SCHEMA_VERSION}"
        )
    if "survivor_ids" not in data.files:
        raise ValueError(f"Trace {trace_path} missing survivor_ids binding")

    surv_sorted = sorted(survivors, key=lambda r: (int(r["layer"]), int(r["idx"])))
    expected_ids = [f"L{int(s['layer'])}#{int(s['idx'])}" for s in surv_sorted]
    trace_ids = [str(x) for x in np.asarray(data["survivor_ids"]).tolist()]
    if trace_ids != expected_ids:
        raise ValueError(
            f"Trace {trace_path} survivor_ids mismatch: trace={trace_ids} vs expected={expected_ids}"
        )

    da = np.asarray(data["delta_a_intact"], dtype=np.float64)
    if da.ndim != 2 or da.shape[1] != len(surv_sorted):
        raise ValueError(
            f"Trace {trace_path} delta_a_intact shape={da.shape} incompatible with K={len(surv_sorted)}"
        )

    def _check_field(key: str, expected: str | None) -> str | None:
        val = _scalar_str(data[key]) if key in data.files else None
        if expected is not None:
            if val is None or val != str(expected):
                raise ValueError(f"Trace {trace_path} {key} mismatch: trace={val!r} vs expected={expected!r}")
        return val

    tr_model = _check_field("model_name", expected_model_name)
    tr_bank = _check_field("bank_name", expected_bank_name)
    tr_state_sha = _check_field("rewire_state_sha256", expected_rewire_state_sha256)
    tr_surv_sha = _check_field("survivors_sha256", expected_survivors_sha256)
    tr_run_id = _check_field("b3_run_id", expected_b3_run_id)
    tr_bank_sha = _check_field("bank_sha256", expected_bank_sha256)

    role_ids = np.asarray(data["role_id"], dtype=np.int64)
    role_names = [str(x) for x in data["role_names"].tolist()]
    cols_t = pec._gather_transported_vectors(
        surv_sorted, down_by_layer, j_by_layer, final_layer=final_layer, preconverted=preconverted
    ).T  # [D, K]

    overall = pec.compute_active_write_svd(da, cols_t, top_k=5)
    by_role: dict[str, Any] = {}
    for rid, rname in enumerate(role_names):
        mask = role_ids == rid
        if int(np.sum(mask)) >= 2:
            by_role[rname] = pec.compute_active_write_svd(da[mask], cols_t, top_k=5)
    return {
        "provenance": {
            "trace_file": trace_path.name,
            "trace_schema_version": schema_v,
            "b3_run_id": tr_run_id,
            "model_name": tr_model,
            "bank_name": tr_bank,
            "rewire_state_sha256": tr_state_sha,
            "survivors_sha256": tr_surv_sha,
            "bank_sha256": tr_bank_sha,
            "survivor_ids": trace_ids,
        },
        "overall": overall,
        "by_role": by_role,
    }


def _resolve_controls_regimes(
    regimes: Sequence[str],
    *,
    include_gold_random: bool = False,
    include_controls: bool = False,
    include_controls_regimes: Sequence[str] | None = None,
) -> list[str]:
    """Resolve deduplicated list of regimes whose controls should be included, in ``regimes`` order."""
    reg_set = set(regimes)
    selected: set[str] = set()
    if include_gold_random and "gold" in reg_set:
        selected.add("gold")
    if include_controls:
        selected.update(reg_set)
    if include_controls_regimes:
        for r in include_controls_regimes:
            if r not in reg_set:
                raise ValueError(
                    f"include_controls_regimes entry {r!r} is not in requested regimes {list(regimes)}"
                )
            selected.add(r)
    return [r for r in regimes if r in selected]


def validate_t1_inventory(
    *,
    regimes: Sequence[str],
    seeds: Sequence[int],
    include_gold_random: bool = False,
    include_controls: bool = False,
    include_controls_regimes: Sequence[str] | None = None,
    include_reset_controls: bool = False,
    n_random_controls: int = 8,
    work_root: Path,
    mirror_root: Path | None,
) -> dict[str, Any]:
    """Fail-loud preflight verifying every requested model exists before computing or overwriting reports."""
    controls_regimes = _resolve_controls_regimes(
        regimes,
        include_gold_random=include_gold_random,
        include_controls=include_controls,
        include_controls_regimes=include_controls_regimes,
    )
    controls_reg_set = set(controls_regimes)
    reset_regimes = set(controls_regimes) if controls_regimes else set(regimes)

    missing_required: list[str] = []
    missing_optional: list[str] = []
    expected_models: list[str] = []
    model_paths: dict[str, dict[str, Any]] = {}

    for reg in regimes:
        rdir = work_root / reg
        mrdir = (mirror_root / reg) if mirror_root else None
        for s in seeds:
            mname = f"{reg}_sparse_s{int(s)}"
            expected_models.append(mname)
            sdir = rdir / f"sparse_{reg}_s{int(s)}"
            if mrdir is not None and not (sdir / "survivors.json").is_file():
                pec.ensure_unit_present_from_mirror(
                    sdir,
                    mrdir / f"sparse_{reg}_s{int(s)}",
                    required_rel_files=("survivors.json",),
                )
            sp = sdir / "survivors.json"
            st = sdir / "rewire_state.safetensors"
            if not sp.is_file():
                missing_required.append(f"sparse:{mname}:{sp}")
            else:
                if not st.is_file():
                    missing_optional.append(f"rewire_state:{mname}:{st}")
                model_paths[mname] = {
                    "kind": "sparse",
                    "regime": reg,
                    "seed": int(s),
                    "surv_path": sp,
                    "state_path": st if st.is_file() else None,
                }

        if include_reset_controls and reg in reset_regimes:
            for s in seeds:
                rname = f"{reg}_reset_l0_s{int(s)}"
                expected_models.append(rname)
                cdir = rdir / "controls" / rname
                if mrdir is not None and not (cdir / "survivors.json").is_file():
                    pec.ensure_unit_present_from_mirror(
                        cdir,
                        mrdir / "controls" / rname,
                        required_rel_files=("survivors.json",),
                    )
                sp = cdir / "survivors.json"
                st = cdir / "rewire_state.safetensors"
                if not sp.is_file():
                    missing_required.append(f"control:{rname}:{sp}")
                else:
                    if not st.is_file():
                        missing_optional.append(f"rewire_state:{rname}:{st}")
                    model_paths[rname] = {
                        "kind": "reset_l0",
                        "regime": reg,
                        "seed": int(s),
                        "surv_path": sp,
                        "state_path": st if st.is_file() else None,
                    }

        if reg in controls_reg_set:
            for m_i in range(int(n_random_controls)):
                rname = f"{reg}_layer_norm_matched_m{m_i}"
                expected_models.append(rname)
                cdir = rdir / "controls" / rname
                if mrdir is not None and not (cdir / "survivors.json").is_file():
                    pec.ensure_unit_present_from_mirror(
                        cdir,
                        mrdir / "controls" / rname,
                        required_rel_files=("survivors.json",),
                    )
                sp = cdir / "survivors.json"
                st = cdir / "rewire_state.safetensors"
                if not sp.is_file():
                    missing_required.append(f"control:{rname}:{sp}")
                else:
                    if not st.is_file():
                        missing_optional.append(f"rewire_state:{rname}:{st}")
                    model_paths[rname] = {
                        "kind": "random_lnm",
                        "regime": reg,
                        "seed": None,
                        "surv_path": sp,
                        "state_path": st if st.is_file() else None,
                    }

    if missing_required:
        raise FileNotFoundError(
            f"T1 geometry preflight inventory failed ({len(missing_required)} missing required input(s)); "
            f"refusing to run or overwrite reports: {missing_required}"
        )
    return {
        "expected_models": expected_models,
        "model_paths": model_paths,
        "missing_optional_inputs": missing_optional,
        "controls_regimes": controls_regimes,
    }


def compute_reset_vs_parent_read_alignment(
    reset_surv: Sequence[Mapping[str, Any]],
    parent_surv: Sequence[Mapping[str, Any]],
    reset_read_vecs: Mapping[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None,
    parent_read_vecs: Mapping[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None,
) -> dict[str, Any]:
    """Compare trained read updates (Δg, Δu) of a ``Reset-L0`` run against its parent sparse run.

    Write-space overlap is identically 1.0 when neuron IDs match, so read-update alignment is the
    non-tautological geometry comparison for ``Reset-L0``.
    """
    r_ids = {(int(x["layer"]), int(x["idx"])) for x in reset_surv}
    p_ids = {(int(x["layer"]), int(x["idx"])) for x in parent_surv}
    same_ids = r_ids == p_ids
    shared = sorted(r_ids & p_ids)

    if reset_read_vecs is None or parent_read_vecs is None:
        return {
            "available": False,
            "same_neuron_ids": same_ids,
            "n_shared_neurons": len(shared),
            "reason": "missing rewire_state.safetensors for reset_l0 or parent sparse",
        }

    per_neuron: list[dict[str, Any]] = []
    cos_dg_vals: list[float] = []
    cos_du_vals: list[float] = []
    for L, idx in shared:
        if (L, idx) not in reset_read_vecs or (L, idx) not in parent_read_vecs:
            continue
        dg_r, du_r = reset_read_vecs[(L, idx)]
        dg_p, du_p = parent_read_vecs[(L, idx)]
        ng_r, ng_p = float(np.linalg.norm(dg_r)), float(np.linalg.norm(dg_p))
        nu_r, nu_p = float(np.linalg.norm(du_r)), float(np.linalg.norm(du_p))
        cos_dg = float(np.dot(dg_r, dg_p) / max(ng_r * ng_p, 1e-12)) if (ng_r > 1e-12 and ng_p > 1e-12) else 0.0
        cos_du = float(np.dot(du_r, du_p) / max(nu_r * nu_p, 1e-12)) if (nu_r > 1e-12 and nu_p > 1e-12) else 0.0
        nr_dg = float(ng_r / max(ng_p, 1e-12))
        nr_du = float(nu_r / max(nu_p, 1e-12))
        cos_dg_vals.append(cos_dg)
        cos_du_vals.append(cos_du)
        per_neuron.append({
            "layer": L,
            "idx": idx,
            "cos_dg": round(cos_dg, 6),
            "cos_du": round(cos_du, 6),
            "norm_ratio_dg": round(nr_dg, 6),
            "norm_ratio_du": round(nr_du, 6),
        })

    if not per_neuron:
        return {
            "available": False,
            "same_neuron_ids": same_ids,
            "n_shared_neurons": len(shared),
            "reason": "no shared neurons with read tensors available",
        }

    return {
        "available": True,
        "same_neuron_ids": same_ids,
        "n_shared_neurons": len(shared),
        "n_compared": len(per_neuron),
        "mean_cos_dg": round(float(np.mean(cos_dg_vals)), 6),
        "mean_cos_du": round(float(np.mean(cos_du_vals)), 6),
        "median_cos_dg": round(float(np.median(cos_dg_vals)), 6),
        "median_cos_du": round(float(np.median(cos_du_vals)), 6),
        "mean_abs_cos_dg": round(float(np.mean(np.abs(cos_dg_vals))), 6),
        "mean_abs_cos_du": round(float(np.mean(np.abs(cos_du_vals))), 6),
        "per_neuron": per_neuron,
    }


def _sv1_cos(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return round(float(abs(np.dot(v1, v2)) / (n1 * n2)), 6)


# ==============================================================================
# 2. End-to-End Driver
# ==============================================================================

def run_t1_geometry_audit(
    *,
    regimes: Sequence[str],
    seeds: Sequence[int],
    include_gold_random: bool = False,
    include_controls: bool = False,
    include_controls_regimes: Sequence[str] | None = None,
    include_reset_controls: bool = False,
    n_random_controls: int = 8,
    model_dir: Path,
    lens_dir: Path,
    work_root: Path,
    mirror_root: Path | None,
    b3_traces_dir: Path | None = None,
    output_tag: str = "",
) -> dict[str, Any]:
    # Fail-loud inventory validation BEFORE loading model weights or writing reports
    inv = validate_t1_inventory(
        regimes=regimes,
        seeds=seeds,
        include_gold_random=include_gold_random,
        include_controls=include_controls,
        include_controls_regimes=include_controls_regimes,
        include_reset_controls=include_reset_controls,
        n_random_controls=n_random_controls,
        work_root=work_root,
        mirror_root=mirror_root,
    )

    import torch
    from transformers import AutoModelForCausalLM

    # Ensure lenses exist
    jlens_path = lens_dir / pec.LLAMA31_JLENS_FILE
    rlens_path = lens_dir / pec.LLAMA31_RLENS_FILE
    if not jlens_path.is_file() or not rlens_path.is_file():
        from huggingface_hub import hf_hub_download

        lens_dir.mkdir(parents=True, exist_ok=True)
        tok_hf = pec.resolve_hf_token()
        for rel in (pec.LLAMA31_JLENS_FILE, pec.LLAMA31_RLENS_FILE):
            if not (lens_dir / rel).is_file():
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
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True)
    downs_f64 = {
        idx: pdc._to_numpy_f64(layer.mlp.down_proj.weight.detach().float().cpu())
        for idx, layer in enumerate(model.model.layers)
    }
    del model
    jlens_f64 = {L: pdc._to_numpy_f64(j) for L, j in jlens.items()}
    rlens_f64 = {L: pdc._to_numpy_f64(j) for L, j in rlens.items()}

    # Load validated survivors & optional rewire_state read alignments
    surv_map: dict[str, list[dict[str, Any]]] = {}
    state_shas: dict[str, str | None] = {}
    surv_shas: dict[str, str] = {}
    read_vecs: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {}
    read_align_report: dict[str, Any] = {}
    static_svd_report: dict[str, Any] = {}

    for mname in inv["expected_models"]:
        meta = inv["model_paths"][mname]
        sp = meta["surv_path"]
        st = meta["state_path"]
        surv = json.loads(sp.read_text(encoding="utf-8"))
        surv_map[mname] = surv
        surv_shas[mname] = pec.file_sha256(sp)
        state_shas[mname] = pec.file_sha256(st) if st is not None else None

        svd_rl = compute_unit_normalized_write_svd(surv, downs_f64, j_by_layer=rlens_f64, preconverted=True)
        svd_raw = compute_unit_normalized_write_svd(surv, downs_f64, j_by_layer=None, preconverted=True)
        static_svd_report[mname] = {
            "raw_space": _strip_vecs(svd_raw),
            "rlens_space": _strip_vecs(svd_rl),
            "_rlens_raw_sv1": svd_rl["raw"]["vectors"][0] if svd_rl["raw"]["n_neurons"] > 0 else None,
        }
        if st is not None:
            ra = compute_read_alignment_from_state(st, surv)
            read_align_report[mname] = ra["per_neuron"]
            read_vecs[mname] = ra["vectors"]

    # Within-recipe residual overlaps (all seed pairs)
    within_overlap: dict[str, Any] = {}
    for reg in regimes:
        keys = [f"{reg}_sparse_s{s}" for s in seeds if f"{reg}_sparse_s{s}" in surv_map]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ka, kb = keys[i], keys[j]
                within_overlap[f"{ka}__vs__{kb}"] = {
                    "raw": compute_residual_subspace_overlap(surv_map[ka], surv_map[kb], downs_f64, preconverted=True),
                    "rlens": compute_residual_subspace_overlap(surv_map[ka], surv_map[kb], downs_f64, j_by_layer=rlens_f64, preconverted=True),
                }

    # Cross-objective SV1 cosines & subset sensitivity (minus CORE5, minus L30 #1457)
    cross_obj: dict[str, Any] = {}
    pairs_to_check = [
        ("k2_sparse_s42", "hard_rft_sparse_s42"),
        ("k2_sparse_s43", "hard_rft_sparse_s43"),
        ("k2_sparse_s42", "hard_rft_sparse_s43"),
        ("k2_sparse_s43", "hard_rft_sparse_s42"),
        ("gold_sparse_s42", "k2_sparse_s42"),
        ("gold_sparse_s42", "hard_rft_sparse_s42"),
    ]
    for ka, kb in pairs_to_check:
        if ka not in surv_map or kb not in surv_map:
            continue
        va = static_svd_report[ka].get("_rlens_raw_sv1")
        vb = static_svd_report[kb].get("_rlens_raw_sv1")
        entry: dict[str, Any] = {
            "sv1_cos_rlens_full": _sv1_cos(va, vb) if (va is not None and vb is not None) else None,
            "overlap_rlens_full": compute_residual_subspace_overlap(
                surv_map[ka], surv_map[kb], downs_f64, j_by_layer=rlens_f64, preconverted=True
            ),
        }
        # Minus CORE5
        sa_nc = [x for x in surv_map[ka] if (int(x["layer"]), int(x["idx"])) not in CORE5]
        sb_nc = [x for x in surv_map[kb] if (int(x["layer"]), int(x["idx"])) not in CORE5]
        if sa_nc and sb_nc:
            sva = compute_unit_normalized_write_svd(sa_nc, downs_f64, j_by_layer=rlens_f64, preconverted=True)["raw"]["vectors"]
            svb = compute_unit_normalized_write_svd(sb_nc, downs_f64, j_by_layer=rlens_f64, preconverted=True)["raw"]["vectors"]
            entry["sv1_cos_rlens_minus_core5"] = _sv1_cos(sva[0], svb[0]) if (sva.shape[0] and svb.shape[0]) else 0.0
        # Cross-regime read cosines on shared neurons
        if ka in read_vecs and kb in read_vecs:
            shared_r = sorted(set(read_vecs[ka].keys()) & set(read_vecs[kb].keys()))
            read_cos = {}
            for L, idx in shared_r:
                dg1, du1 = read_vecs[ka][(L, idx)]
                dg2, du2 = read_vecs[kb][(L, idx)]
                read_cos[f"L{L}#{idx}"] = {
                    "cos_dg": round(float(np.dot(dg1, dg2) / max(np.linalg.norm(dg1) * np.linalg.norm(dg2), 1e-12)), 6),
                    "cos_du": round(float(np.dot(du1, du2) / max(np.linalg.norm(du1) * np.linalg.norm(du2), 1e-12)), 6),
                }
            entry["shared_read_cosines"] = read_cos
        cross_obj[f"{ka}__vs__{kb}"] = entry

    # Hard-RFT sensitivity without L30 #1457
    hrft_no_l30: dict[str, Any] = {}
    for s in seeds:
        k = f"hard_rft_sparse_s{s}"
        if k not in surv_map:
            continue
        sub = [x for x in surv_map[k] if not (int(x["layer"]) == 30 and int(x["idx"]) == 1457)]
        hrft_no_l30[k] = _strip_vecs(
            compute_unit_normalized_write_svd(sub, downs_f64, j_by_layer=rlens_f64, preconverted=True)
        )

    # Random LNM vs reference sparse write-space alignment (excludes tautological Reset-L0 write overlap)
    controls_vs_sparse: dict[str, Any] = {}
    for reg in inv["controls_regimes"]:
        ref_key = f"{reg}_sparse_s{int(seeds[0])}" if seeds else None
        if ref_key is None or ref_key not in surv_map:
            continue
        v_ref = static_svd_report[ref_key].get("_rlens_raw_sv1")
        reg_cmp: dict[str, Any] = {}
        for mname in inv["expected_models"]:
            meta = inv["model_paths"][mname]
            if meta["regime"] != reg or meta["kind"] != "random_lnm":
                continue
            v_ctrl = static_svd_report[mname].get("_rlens_raw_sv1")
            reg_cmp[f"{mname}__vs__{ref_key}"] = {
                "kind": meta["kind"],
                "sv1_cos_rlens": _sv1_cos(v_ctrl, v_ref) if (v_ctrl is not None and v_ref is not None) else None,
                "overlap_rlens": compute_residual_subspace_overlap(
                    surv_map[mname], surv_map[ref_key], downs_f64, j_by_layer=rlens_f64, preconverted=True
                ),
                "overlap_raw": compute_residual_subspace_overlap(
                    surv_map[mname], surv_map[ref_key], downs_f64, preconverted=True
                ),
            }
        controls_vs_sparse[reg] = reg_cmp

    # Reset-L0 vs same-seed parent sparse: compare trained read updates (Δg, Δu), NOT identical write IDs
    reset_read_cmp: dict[str, Any] = {}
    for mname in inv["expected_models"]:
        meta = inv["model_paths"][mname]
        if meta["kind"] != "reset_l0":
            continue
        reg = meta["regime"]
        s = meta["seed"]
        parent_key = f"{reg}_sparse_s{int(s)}"
        if parent_key not in surv_map:
            continue
        reset_read_cmp.setdefault(reg, {})[f"{mname}__vs__{parent_key}"] = compute_reset_vs_parent_read_alignment(
            surv_map[mname],
            surv_map[parent_key],
            read_vecs.get(mname),
            read_vecs.get(parent_key),
        )

    # Strip temporary vectors before JSON write
    for v in static_svd_report.values():
        v.pop("_rlens_raw_sv1", None)

    # Active-write W(t) PR from verified B3 .npz traces (strict binding to IDs, checkpoint & bank hashes)
    tag_suffix = f"_{output_tag}" if output_tag else ""
    t_dir = b3_traces_dir or (work_root / "analysis" / f"b3_traces{tag_suffix}")
    active_pr: dict[str, Any] = {"available": False, "traces_dir": str(t_dir), "b3_run_id": None, "models": {}}
    if t_dir.is_dir():
        manifest_path = t_dir / "traces_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_run_id = str(manifest.get("b3_run_id", "")) or None
            active_pr["b3_run_id"] = expected_run_id
            candidates = []
            for entry in manifest.get("traces", []):
                fp = t_dir / str(entry["trace_file"])
                if not fp.is_file():
                    raise FileNotFoundError(f"Trace listed in {manifest_path} is missing: {fp}")
                actual_sha = pec.file_sha256(fp)
                if entry.get("trace_sha256") and actual_sha != str(entry["trace_sha256"]):
                    raise ValueError(f"Trace SHA-256 mismatch for {fp}: actual={actual_sha} vs manifest={entry['trace_sha256']}")
                candidates.append((fp, str(entry["model_name"]), str(entry["bank_name"]), entry.get("bank_sha256"), expected_run_id))
        else:
            candidates = []
            for fp in sorted(t_dir.glob("*.npz")):
                if "__" not in fp.stem:
                    continue
                mname, bname = fp.stem.split("__", 1)
                candidates.append((fp, mname, bname, None, None))
        if candidates:
            active_pr["available"] = True
            for fp, mname, bname, exp_bank_sha, exp_run_id in candidates:
                if mname not in surv_map:
                    continue
                kw = dict(
                    expected_model_name=mname,
                    expected_bank_name=bname,
                    expected_rewire_state_sha256=state_shas.get(mname),
                    expected_survivors_sha256=surv_shas.get(mname),
                    expected_b3_run_id=exp_run_id,
                    expected_bank_sha256=exp_bank_sha,
                    preconverted=True,
                )
                active_pr["models"].setdefault(mname, {})[bname] = {
                    "raw": compute_active_write_pr_from_trace(fp, surv_map[mname], downs_f64, **kw),
                    "jlens": compute_active_write_pr_from_trace(fp, surv_map[mname], downs_f64, j_by_layer=jlens_f64, **kw),
                    "rlens": compute_active_write_pr_from_trace(fp, surv_map[mname], downs_f64, j_by_layer=rlens_f64, **kw),
                }
    if not active_pr["available"]:
        active_pr["reason"] = "b3 traces not found"

    if set(surv_map.keys()) != set(inv["expected_models"]):
        raise RuntimeError(
            f"T1 inventory mismatch: expected={inv['expected_models']} vs evaluated={sorted(surv_map.keys())}"
        )

    out = {
        "stage": "phase_e_t1_geometry_audit_v2",
        "complete": True,
        "output_tag": output_tag,
        "regimes": list(regimes),
        "seeds": [int(s) for s in seeds],
        "controls_regimes": inv["controls_regimes"],
        "include_reset_controls": bool(include_reset_controls),
        "expected_models": inv["expected_models"],
        "evaluated_models": sorted(surv_map.keys()),
        "missing_optional_inputs": inv["missing_optional_inputs"],
        "static_write_svd": static_svd_report,
        "within_recipe_residual_overlap": within_overlap,
        "cross_objective_alignment": cross_obj,
        "controls_vs_sparse_alignment": controls_vs_sparse,
        "reset_l0_vs_parent_read_alignment": reset_read_cmp,
        "hard_rft_without_l30_1457": hrft_no_l30,
        "read_update_alignment": read_align_report,
        "active_write_pr": active_pr,
    }
    out_path = work_root / "analysis" / f"t1_geometry_audit{tag_suffix}.json"
    pdc.write_json_atomic(out_path, out)
    if mirror_root is not None:
        pec.mirror_file_bytes(out_path, mirror_root / "analysis" / out_path.name)
    print(f"[DONE t1_geometry_audit] saved={out_path} | active_pr_available={active_pr['available']}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase E T1 Geometry & Active-Write W(t) Audit")
    ap.add_argument("--regimes", default="gold,k2,hard_rft")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--include-gold-random", action="store_true")
    ap.add_argument("--include-controls", action="store_true")
    ap.add_argument("--include-controls-regimes", default="")
    ap.add_argument("--include-reset-controls", action="store_true")
    ap.add_argument("--n-random-controls", type=int, default=8)
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--lens-dir", type=Path, default=Path("/root/lenses"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--b3-traces-dir", type=Path, default=None)
    ap.add_argument("--output-tag", type=str, default="")
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args(argv)

    ctrl_reg_list = [r.strip() for r in args.include_controls_regimes.split(",") if r.strip()]
    run_t1_geometry_audit(
        regimes=[r.strip() for r in args.regimes.split(",") if r.strip()],
        seeds=args.seeds,
        include_gold_random=args.include_gold_random,
        include_controls=args.include_controls,
        include_controls_regimes=ctrl_reg_list or None,
        include_reset_controls=args.include_reset_controls,
        n_random_controls=args.n_random_controls,
        model_dir=args.model_dir,
        lens_dir=args.lens_dir,
        work_root=args.work_root,
        mirror_root=args.mirror_root,
        b3_traces_dir=args.b3_traces_dir,
        output_tag=args.output_tag,
    )
    if args.upload_hf:
        adir = args.work_root / "analysis"
        if adir.is_dir():
            pec.upload_folder_to_hf(adir, path_in_repo=f"{pec.HF_BACKUP_PREFIX}/analysis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
