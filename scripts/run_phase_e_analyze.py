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

    val_items = pdc.load_items_or_sequences(data_dir / f"{regime}_val.jsonl")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)

    # Precompute Llama-3.1 token tags for every val item
    tags_per_item: list[list[dict[str, Any]]] = []
    for it in val_items:
        p_len = int(it["prompt_tokens"])
        resp_ids = [int(x) for x in it["input_ids"][p_len:]]
        resp_strs = [tok.decode([tid], skip_special_tokens=False) for tid in resp_ids]
        tags_per_item.append(
            pdc.classify_response_tokens(resp_ids, resp_strs, special_ids=pec.LLAMA3_SPECIAL_IDS)
        )

    print(f"[ce_decomp:{regime}] Computing Base & Dense per-token FP32 NLL on {len(val_items)} val items ...", flush=True)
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

    # Load fresh base + FastRewireMLP once for all sparse/control models
    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    pec.install_fast_rewire(base, rank=1, seed=42)
    pec.set_fast_rewire_gate(base, None)

    rdir = work_root / regime
    targets: list[tuple[str, Path]] = []
    for s in (42, 43):
        p = rdir / f"sparse_{regime}_s{s}" / "rewire_state.safetensors"
        if p.exists():
            targets.append((f"{regime}_sparse_s{s}", p))
    for s in (42, 43):
        p = rdir / "controls" / f"{regime}_reset_l0_s{s}" / "rewire_state.safetensors"
        if p.exists():
            targets.append((f"{regime}_reset_l0_s{s}", p))
    for m in range(8):
        p = rdir / "controls" / f"{regime}_layer_norm_matched_m{m}" / "rewire_state.safetensors"
        if p.exists():
            targets.append((f"{regime}_layer_norm_matched_m{m}", p))

    results: dict[str, Any] = {}
    for name, state_path in targets:
        pec.load_fast_rewire_state(base, state_path)
        sp_nlls = _per_token_nll_list(base, val_items, pad_token_id=pec.LLAMA3_END_OF_TEXT_ID)
        problems = []
        for bn, dn, sn, tags in zip(base_nlls, dense_nlls, sp_nlls, tags_per_item):
            problems.append({
                "g_dense": (bn - dn).tolist(),
                "g_sparse": (bn - sn).tolist(),
                "tags": tags,
            })
        agg = pdc.aggregate_token_gains(problems, min_dense_contrib=0.005, n_bootstrap=n_bootstrap, seed=42)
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
    summary = {"regime": regime, "n_val": len(val_items), "models": results}
    pdc.write_json_atomic(out_path, summary)
    if mirror_root:
        pec.mirror_file_bytes(out_path, mirror_root / regime / "analysis" / "ce_decomp_val473.json")
    return summary


# ==============================================================================
# 2. CPU Experiments A, B, and C + MATH-500 OOD Summary
# ==============================================================================

def run_behavioral_abc(
    *,
    regime: str,
    work_root: Path,
    mirror_root: Path | None,
    gsm8k_test_parquet: Path,
) -> dict[str, Any]:
    rdir = work_root / regime
    eval_dir = rdir / "eval_test1319"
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
        for s in (42, 43):
            sn = f"{regime}_sparse_s{s}"
            if (eval_dir / sn / "responses.jsonl").exists():
                arm_a_fid[sn] = ab.compute_exp_c_fidelity(qids, base_recs, dense_recs, ab.load_model_records(eval_dir / sn))
        beh.setdefault("exp_c_fidelity", {}).setdefault(regime, {})["arm_a_sparse_per_model"] = arm_a_fid

    # Summarize MATH-500 OOD if present
    math_sum_path = rdir / "eval_math500" / "math500_summary.json"
    if math_sum_path.exists():
        ms = json.loads(math_sum_path.read_text(encoding="utf-8"))["models"]
        r_accs = [ms[k]["acc"] for k in sorted(ms) if k.startswith(f"{regime}_reset_l0_")]
        l_accs = [ms[k]["acc"] for k in sorted(ms) if k.startswith(f"{regime}_layer_norm_matched_m")]
        mwu = {}
        if r_accs and l_accs:
            mwu = {
                "reset_l0_mean": round(float(np.mean(r_accs)), 6),
                "lnm_mean": round(float(np.mean(l_accs)), 6),
                "mwu_two_sided": pdc.exact_mann_whitney_u_pvalue(r_accs, l_accs, alternative="two-sided"),
            }
        beh["math500_ood"] = {"models": ms, "reset_l0_vs_lnm": mwu}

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
    jlens = pec.load_neuronpedia_lens_pt(jlens_path)
    rlens = pec.load_neuronpedia_lens_pt(rlens_path)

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

    rdir = work_root / regime
    s42 = json.loads((rdir / f"sparse_{regime}_s42" / "survivors.json").read_text(encoding="utf-8"))
    s43 = json.loads((rdir / f"sparse_{regime}_s43" / "survivors.json").read_text(encoding="utf-8"))

    # 1. 18-probe decoding for s42, s43, and every Random LNM draw (using R-Lens & J-Lens)
    probe_stats: dict[str, Any] = {}
    for label, surv in ((f"{regime}_sparse_s42", s42), (f"{regime}_sparse_s43", s43)):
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

    # Also decode top-5 write SVD directions for s42 & s43
    sparse_svd: dict[str, Any] = {}
    for label, surv in ((f"{regime}_sparse_s42", s42), (f"{regime}_sparse_s43", s43)):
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
    ap.add_argument("--regime", choices=("scout", "gold", "k2", "hard_rft"), required=True)
    ap.add_argument("--only", default="ce_decomp,behavior,lenses", help="Comma-separated stages to run")
    ap.add_argument("--model-dir", type=Path, default=Path("/root/models/llama3.1-8b-it"))
    ap.add_argument("--lens-dir", type=Path, default=Path("/root/lenses"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/phase-e-work/data"))
    ap.add_argument("--work-root", type=Path, default=Path("/root/phase-e-work"))
    ap.add_argument("--mirror-root", type=Path, default=Path("/workspace/neuron-audit/c-attribution/phase-e"))
    ap.add_argument("--gsm8k-test-parquet", type=Path, default=None)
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
