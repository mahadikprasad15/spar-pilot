"""Pre-Phase-C Diagnostics (D1: B4b Centered & Post-RMSNorm PR; D2: Step-32 Top-K Truncation).

Runs two fast, resumable, IEEE-FP32 diagnostics (~5 min total on A100-80GB) to cleanly separate
Hypothesis H1 (Run A optimization failure) vs. Hypothesis H2 (GRPO genuinely more distributed
in logit/neuron space than SFT) before launching full Phase C training:

  - d1 : Re-measures final-layer Δh_final across all 4 Dense LoRA arms (Gold, k=2, Off-GRPO,
         On-GRPO) reporting BOTH:
           (a) Pre-RMSNorm uncentered AND centered PR / d90 / d95 / mean-shift frac / radial frac
           (b) Post-RMSNorm uncentered AND centered PR / d90 / d95 / mean-shift frac
           (c) Exact full-vocab token KL on the shared base greedy val128 stream.
         (Note: Phase C's pool-matched beta_kl starting scale comes strictly from
         ``rewire_offgrpo_launch references``, where delta_j and KL* share the same val128 pool.)

  - d2 : Loads Run A's saved pre-cliff checkpoint (default: step 32, where val128 hit 87.50%
         with all 250,880 neurons open), ranks all neurons by exact empirical output write energy
         (||v_j||_2 * rms_t(Δa_j(t))) — strictly out-of-sample on train-512 completions when
         ``--rank-pool`` is given (or on val128 if omitted) — and sweeps top-K truncation
         (K in [0, 16, 32, 64, 128, 512, 2048, all]) while keeping each kept neuron's exact
         step-32 deterministic gate value z_det (never rescaling z_det -> 1.0). Logs greedy
         val128 accuracy, length, style markers, and exact full-vocab KL for every K.

Usage on A100 Pod (with sl-0 mounted at /workspace):
  python scripts/run_phase_c_diagnostics.py \\
      --out-dir /workspace/neuron-audit/c-attribution/phase-c-diagnostics \\
      --stages d1,d2
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import c_attribution_generation as cg  # noqa: E402
from pilot_eval import hard_concrete as hc  # noqa: E402
from pilot_eval import rewire_module as rm  # noqa: E402
from scripts import run_phase_b_causal_suite as pb  # noqa: E402

DEFAULT_K_VALUES: tuple[int | str, ...] = (0, 16, 32, 64, 128, 512, 2048, "all")


def _get_decoder_layers_and_norm(model: torch.nn.Module) -> tuple[Any, torch.nn.Module]:
    for base_path in (("model",), ("base_model", "model", "model")):
        node: Any = model
        ok = True
        for attr in base_path:
            if not hasattr(node, attr):
                ok = False
                break
            node = getattr(node, attr)
        if ok and hasattr(node, "layers") and hasattr(node, "norm"):
            return node.layers, node.norm
    raise ValueError("cannot find decoder layers and final norm on model")


def compute_spectrum_stats(
    sum_outer: torch.Tensor,
    sum_vec: torch.Tensor,
    total_tok: int,
    total_sq_norm: float,
) -> dict[str, Any]:
    """Compute exact uncentered and centered covariance spectra on the tensor's current device."""
    n = max(int(total_tok), 1)
    c_unc = sum_outer.double() / float(n)
    mu = sum_vec.double() / float(n)
    c_cen = c_unc - torch.outer(mu, mu)

    def _eig_summary(mat: torch.Tensor) -> dict[str, Any]:
        # Symmetrize and run eigvalsh on mat.device (CUDA in ~3ms; avoids CPU OpenMP/LAPACK spin)
        sym = 0.5 * (mat + mat.T)
        eigs = torch.linalg.eigvalsh(sym).clamp(min=0.0).flip(0).detach().cpu().numpy()
        s1 = float(eigs.sum())
        s2 = float(np.square(eigs).sum())
        pr = (s1 * s1) / max(s2, 1e-18) if s1 > 0.0 else 0.0
        if s1 > 0.0:
            cum = np.cumsum(eigs) / s1
            d90 = int(np.searchsorted(cum, 0.90) + 1)
            d95 = int(np.searchsorted(cum, 0.95) + 1)
            top10 = [round(float(x / s1), 4) for x in eigs[:10]]
        else:
            d90 = 0
            d95 = 0
            top10 = [0.0] * min(10, len(eigs))
        return {
            "rms_norm": round(math.sqrt(max(s1, 0.0)), 4),
            "participation_ratio": round(float(pr), 2),
            "pc1_frac": top10[0] if top10 else 0.0,
            "d90": d90,
            "d95": d95,
            "top10_var_frac": top10,
        }

    mean_sq = float(total_sq_norm) / float(n)
    mu_sq = float(mu.pow(2).sum().item())
    mean_shift_frac = mu_sq / max(mean_sq, 1e-18) if mean_sq > 0.0 else 0.0

    return {
        "n_answer_tokens": int(total_tok),
        "mean_shift_energy_frac": round(float(mean_shift_frac), 4),
        "uncentered": _eig_summary(c_unc),
        "centered": _eig_summary(c_cen),
    }


def _load_lora_delta_spec(adapter_dir: str | Path) -> tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Load rank-k LoRA (A, B) factor pairs into CPU memory once for fast zero-I/O overlays."""
    ad = Path(adapter_dir)
    cfg = json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", rank))
    scale = alpha / float(rank)
    st_path = ad / "adapter_model.safetensors"
    state = load_file(str(st_path)) if st_path.is_file() else torch.load(ad / "adapter_model.bin", map_location="cpu")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        if ".lora_A." in key:
            base = key.split(".lora_A.")[0].replace("base_model.model.", "")
            pairs.setdefault(base, {})["A"] = tensor.detach().cpu().float()
        elif ".lora_B." in key:
            base = key.split(".lora_B.")[0].replace("base_model.model.", "")
            pairs.setdefault(base, {})["B"] = tensor.detach().cpu().float()
    resolved = {k: (v["A"], v["B"]) for k, v in pairs.items() if "A" in v and "B" in v}
    if not resolved:
        raise ValueError(f"{ad}: no LoRA A/B pairs found")
    return scale, resolved


@contextlib.contextmanager
def _toggleable_lora_overlay(
    model: torch.nn.Module,
    scale: float,
    pairs: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> Iterator[Any]:
    """Attach zero-copy GPU forward hooks for one LoRA adapter with an O(1) on/off toggle."""
    modules_by_name = dict(model.named_modules())
    flag = [True]
    handles = []
    try:
        for name, (a_cpu, b_cpu) in pairs.items():
            mod = modules_by_name.get(name)
            if mod is None or not hasattr(mod, "weight"):
                raise KeyError(f"module {name!r} not found in model for LoRA overlay")
            dev = mod.weight.device
            dt = mod.weight.dtype
            a_t = a_cpu.to(device=dev, dtype=dt)
            b_t = (b_cpu * float(scale)).to(device=dev, dtype=dt)

            def _make_hook(a_mat: torch.Tensor, b_mat: torch.Tensor) -> Any:
                def _hook(_m: Any, inp: Any, out: Any) -> Any:
                    if not flag[0]:
                        return out
                    x = inp[0]
                    return out + (x @ a_mat.T) @ b_mat.T
                return _hook

            handles.append(mod.register_forward_hook(_make_hook(a_t, b_t)))

        def _set_enabled(val: bool) -> None:
            flag[0] = bool(val)

        yield _set_enabled
    finally:
        for h in handles:
            h.remove()


def _answer_positions(item: Mapping[str, Any]) -> list[int]:
    input_ids = item["input_ids"]
    labels = item["labels"]
    p_len = int(item.get("prompt_tokens") or len(item["prompt_ids"]))
    ans_pos = [t for t in range(len(input_ids) - 1) if (t + 1) >= p_len and int(labels[t + 1]) != -100]
    if not ans_pos:
        ans_pos = list(range(max(len(input_ids) - 1, 1)))
    return ans_pos


def run_stage_d1_effective_rank(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
    dense_adapters: Mapping[str, str | Path],
) -> dict[str, Any]:
    """D1 (B4b): Uncentered & centered pre-RMSNorm + post-RMSNorm spectra and exact full-vocab KL."""
    t0 = time.time()
    device = next(model.parameters()).device
    layers, final_norm = _get_decoder_layers_and_norm(model)
    last_layer = layers[-1]
    hidden_dim = int(model.config.hidden_size)

    loaded_specs: dict[str, tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}
    for arm_name, adir in dense_adapters.items():
        if Path(adir).exists():
            loaded_specs[arm_name] = _load_lora_delta_spec(adir)
    if not loaded_specs:
        raise ValueError("no existing dense adapters found for Stage D1")

    cap_pre: list[torch.Tensor] = []
    cap_post: list[torch.Tensor] = []

    def _pre_hook(_mod: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        cap_pre.append(h[0].detach().to(torch.float32))

    def _post_hook(_mod: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        cap_post.append(h[0].detach().to(torch.float32))

    rewire_off = rm.off(model) if any(isinstance(l.mlp, rm.RewireMLP) for l in layers) else contextlib.nullcontext()
    h1 = last_layer.register_forward_hook(_pre_hook)
    h2 = final_norm.register_forward_hook(_post_hook)
    model.eval()

    arms_out: dict[str, Any] = {}
    try:
        with torch.no_grad(), rewire_off:
            for arm_name, (scale, pairs) in loaded_specs.items():
                t_arm = time.time()
                pre_outer = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64, device=device)
                pre_sum = torch.zeros((hidden_dim,), dtype=torch.float64, device=device)
                pre_sq = 0.0
                pre_radial_sq = 0.0
                post_outer = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64, device=device)
                post_sum = torch.zeros((hidden_dim,), dtype=torch.float64, device=device)
                post_sq = 0.0
                kl_rev_sum = 0.0
                kl_fwd_sum = 0.0
                n_tok = 0

                with _toggleable_lora_overlay(model, scale, pairs) as set_lora_on:
                    for idx_it, it in enumerate(items, 1):
                        ids_t = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
                        pos_t = torch.tensor(_answer_positions(it), dtype=torch.long, device=device)

                        set_lora_on(False)
                        cap_pre.clear()
                        cap_post.clear()
                        base_logits = model(input_ids=ids_t, use_cache=False).logits[0, pos_t].float()
                        base_logp = F.log_softmax(base_logits, dim=-1)
                        base_p = base_logp.exp()
                        base_pre = cap_pre[0][pos_t].double()
                        base_post = cap_post[0][pos_t].double()
                        base_pre_hat = base_pre / base_pre.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        del base_logits

                        set_lora_on(True)
                        cap_pre.clear()
                        cap_post.clear()
                        dense_logits = model(input_ids=ids_t, use_cache=False).logits[0, pos_t].float()
                        dense_logp = F.log_softmax(dense_logits, dim=-1)
                        dense_p = dense_logp.exp()

                        dh_pre = cap_pre[0][pos_t].double() - base_pre
                        dh_post = cap_post[0][pos_t].double() - base_post
                        radial_proj = (dh_pre * base_pre_hat).sum(dim=-1)

                        kl_rev = (dense_p * (dense_logp - base_logp)).sum(dim=-1).clamp(min=0.0)
                        kl_fwd = (base_p * (base_logp - dense_logp)).sum(dim=-1).clamp(min=0.0)

                        pre_outer += dh_pre.T @ dh_pre
                        pre_sum += dh_pre.sum(dim=0)
                        pre_sq += float(dh_pre.pow(2).sum().item())
                        pre_radial_sq += float(radial_proj.pow(2).sum().item())
                        post_outer += dh_post.T @ dh_post
                        post_sum += dh_post.sum(dim=0)
                        post_sq += float(dh_post.pow(2).sum().item())
                        kl_rev_sum += float(kl_rev.sum().item())
                        kl_fwd_sum += float(kl_fwd.sum().item())
                        n_tok += int(pos_t.numel())
                        del base_logp, base_p, dense_logits, dense_logp, dense_p
                        if idx_it % 32 == 0 or idx_it == len(items):
                            print(f"  [D1] {arm_name}: {idx_it}/{len(items)} items ({time.time() - t_arm:.1f}s)", flush=True)

                n_safe = max(int(n_tok), 1)
                pre_spec = compute_spectrum_stats(pre_outer, pre_sum, n_safe, pre_sq)
                pre_spec["radial_energy_frac"] = round(float(pre_radial_sq / max(pre_sq, 1e-18)), 4)
                post_spec = compute_spectrum_stats(post_outer, post_sum, n_safe, post_sq)
                kl_rev_mean = float(kl_rev_sum / float(n_safe))
                kl_fwd_mean = float(kl_fwd_sum / float(n_safe))
                arms_out[arm_name] = {
                    "n_answer_tokens": n_safe,
                    "pre_norm": pre_spec,
                    "post_norm": post_spec,
                    "kl_reverse_dense_to_base": round(kl_rev_mean, 8),
                    "kl_forward_base_to_dense": round(kl_fwd_mean, 8),
                }
    finally:
        h1.remove()
        h2.remove()

    return {
        "complete": True,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def measure_empirical_neuron_write_energy(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Measure exact empirical per-neuron output write RMS ``||v_j||_2 * rms_t(Δa_j(t))`` on ``items``.

    Assumes ``model`` already has ``RewireMLP`` installed and the target sparse checkpoint loaded
    with ``enabled = True`` and deterministic gates.
    """
    device = next(model.parameters()).device
    mods = rm.modules(model)
    n_layers = len(mods)
    inter = int(mods[0].intermediate_size)
    down_norms = torch.stack(
        [m.down_proj.weight.detach().float().norm(dim=0).cpu() for m in mods], dim=0
    )  # [L, inter]

    sum_sq_da = torch.zeros((n_layers, inter), dtype=torch.float64)
    total_tok = 0

    def _capture_activations(input_ids: torch.Tensor, pos_t: torch.Tensor) -> list[torch.Tensor]:
        acts: list[torch.Tensor | None] = [None] * n_layers
        handles = []
        for idx, m in enumerate(mods):
            def _make_hook(layer_i: int) -> Any:
                def _hook(_mod: Any, inp: Any) -> None:
                    x = inp[0][0, pos_t].detach().float()
                    acts[layer_i] = x
                return _hook
            handles.append(m.down_proj.register_forward_pre_hook(_make_hook(idx)))
        try:
            _ = model(input_ids=input_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return [a for a in acts if a is not None]

    model.eval()
    prev_gates = [m.gate for m in mods]
    prev_enabled = [m.enabled for m in mods]
    rm.set_gate(model, rm.default_gate)
    try:
        with torch.no_grad():
            for it in items:
                ids_t = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
                pos_t = torch.tensor(_answer_positions(it), dtype=torch.long, device=device)
                with rm.off(model):
                    base_acts = _capture_activations(ids_t, pos_t)
                for m in mods:
                    m.enabled = True
                rewired_acts = _capture_activations(ids_t, pos_t)
                for l_idx in range(n_layers):
                    da = (rewired_acts[l_idx] - base_acts[l_idx]).double()
                    sum_sq_da[l_idx] += da.pow(2).sum(dim=0).cpu()
                total_tok += int(pos_t.numel())
    finally:
        for m, g, en in zip(mods, prev_gates, prev_enabled):
            m.gate = g
            m.enabled = en

    rms_da = torch.sqrt(sum_sq_da / float(max(total_tok, 1)))
    write_rms = (rms_da * down_norms.double()).numpy()  # [L, inter]
    energy_sq = np.square(write_rms).ravel()
    s1 = float(energy_sq.sum())
    s2 = float(np.square(energy_sq).sum())
    neuron_pr = (s1 * s1) / max(s2, 1e-18) if s1 > 0.0 else 0.0
    order = np.argsort(-energy_sq)
    sorted_e = energy_sq[order]
    cum_e = np.cumsum(sorted_e) / max(s1, 1e-18) if s1 > 0.0 else np.zeros_like(sorted_e)

    z_det_grid = np.stack(
        [hc.deterministic_gate(m.rewire_log_alpha.detach().float()).cpu().numpy() for m in mods], axis=0
    )
    la_grid = np.stack([m.rewire_log_alpha.detach().float().cpu().numpy() for m in mods], axis=0)
    top_n = min(64, int(order.size))
    top_neurons = []
    for flat_idx in order[:top_n]:
        l_i, n_i = divmod(int(flat_idx), inter)
        top_neurons.append({
            "layer": int(l_i),
            "neuron": int(n_i),
            "write_rms": round(float(write_rms[l_i, n_i]), 6),
            "z_det": round(float(z_det_grid[l_i, n_i]), 5),
            "log_alpha": round(float(la_grid[l_i, n_i]), 5),
            "down_norm": round(float(down_norms[l_i, n_i].item()), 5),
        })

    conc = {
        "n_answer_tokens": int(total_tok),
        "total_neurons": int(order.size),
        "nonzero_z_det": int((z_det_grid > 0.0).sum()),
        "neuron_energy_pr": round(float(neuron_pr), 2),
        "d90_neurons": int(np.searchsorted(cum_e, 0.90) + 1) if s1 > 0.0 else 0,
        "d95_neurons": int(np.searchsorted(cum_e, 0.95) + 1) if s1 > 0.0 else 0,
        "top_k_energy_frac": {
            str(k): round(float(cum_e[min(k, order.size) - 1]), 5)
            for k in (16, 32, 64, 128, 512, 2048)
            if order.size > 0
        },
        "top_64_neurons": top_neurons,
    }
    return write_rms, conc


def measure_exact_kl_vs_base(
    model: torch.nn.Module,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Measure exact full-vocab KL(pi_active || pi_base) and KL(pi_base || pi_active) on ``items``."""
    device = next(model.parameters()).device
    kl_rev_sum = 0.0
    kl_fwd_sum = 0.0
    n_tok = 0
    model.eval()
    with torch.no_grad():
        for it in items:
            ids_t = torch.tensor([it["input_ids"]], dtype=torch.long, device=device)
            pos_t = torch.tensor(_answer_positions(it), dtype=torch.long, device=device)
            with rm.off(model):
                base_logp = F.log_softmax(model(input_ids=ids_t, use_cache=False).logits[0, pos_t].float(), dim=-1)
                base_p = base_logp.exp()
            cur_logp = F.log_softmax(model(input_ids=ids_t, use_cache=False).logits[0, pos_t].float(), dim=-1)
            cur_p = cur_logp.exp()
            kl_rev_sum += float((cur_p * (cur_logp - base_logp)).sum(dim=-1).clamp(min=0.0).sum().item())
            kl_fwd_sum += float((base_p * (base_logp - cur_logp)).sum(dim=-1).clamp(min=0.0).sum().item())
            n_tok += int(pos_t.numel())
    denom = float(max(n_tok, 1))
    return {
        "kl_reverse_to_base": round(kl_rev_sum / denom, 8),
        "kl_forward_from_base": round(kl_fwd_sum / denom, 8),
        "n_answer_tokens": int(n_tok),
    }


@contextlib.contextmanager
def topk_preserve_z_det_mask(
    model: torch.nn.Module,
    keep_by_layer: Mapping[int, torch.Tensor],
) -> Iterator[None]:
    """Keep each retained neuron's exact deterministic ``z_det`` value while zeroing all pruned neurons."""
    mods = rm.modules(model)
    prev_gates = [m.gate for m in mods]
    prev_enabled = [m.enabled for m in mods]
    device = next(model.parameters()).device
    masks = {int(L): t.to(device=device, dtype=torch.float32) for L, t in keep_by_layer.items()}

    def _masked_gate(layer: int, log_alpha: torch.Tensor) -> torch.Tensor:
        z = hc.deterministic_gate(log_alpha)
        m = masks.get(int(layer))
        return z * m if m is not None else torch.zeros_like(z)

    for m in mods:
        m.enabled = True
    rm.set_gate(model, _masked_gate)
    try:
        yield
    finally:
        for m, g, en in zip(mods, prev_gates, prev_enabled):
            m.gate = g
            m.enabled = en


def load_rank_items_from_offline_pool(
    pool_windows_path: str | Path,
    *,
    max_prompts: int = 64,
) -> list[dict[str, Any]]:
    """Build out-of-sample ranking items from train-512 ``windows.json`` (draw 0 of first ``max_prompts`` prompts)."""
    p = Path(pool_windows_path)
    if p.is_dir():
        p = p / "windows.json"
    windows = json.loads(p.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for win in windows:
        for row in win:
            prompt_ids = [int(t) for t in row["input_ids"]]
            draws = sorted(row["draws"], key=lambda d: int(d["draw_index"]))
            comp_ids = [int(t) for t in draws[0]["generated_token_ids"]]
            full_ids = prompt_ids + comp_ids
            labels = ([-100] * len(prompt_ids)) + comp_ids
            out.append({
                "id": str(row["id"]),
                "prompt_ids": prompt_ids,
                "prompt_tokens": len(prompt_ids),
                "input_ids": full_ids,
                "labels": labels,
            })
            if len(out) >= int(max_prompts):
                return out
    return out


def run_stage_d2_step32_truncation(
    model: torch.nn.Module,
    tokenizer: Any,
    val_items: Sequence[Mapping[str, Any]],
    kl_items: Sequence[Mapping[str, Any]],
    ckpt_dir: str | Path,
    *,
    rank_items: Sequence[Mapping[str, Any]] | None = None,
    k_values: Sequence[int | str] = DEFAULT_K_VALUES,
    batch_size: int = 32,
    cap: int = cg.CAP,
) -> dict[str, Any]:
    """D2: Rank neurons at saved checkpoint (e.g. step-32) by empirical write energy and sweep top-K."""
    t0 = time.time()
    pb.load_sparse_rewire_state(model, ckpt_dir)
    mods = rm.modules(model)
    n_layers = len(mods)
    inter = int(mods[0].intermediate_size)
    total_neurons = n_layers * inter

    ranking_data = rank_items if rank_items is not None else kl_items
    ranking_source = "out-of-sample-rank-pool" if rank_items is not None else "val128-in-sample"
    write_rms, concentration = measure_empirical_neuron_write_energy(model, ranking_data)
    concentration["ranking_source"] = ranking_source
    concentration["ranking_items"] = len(ranking_data)
    flat_order = np.argsort(-write_rms.ravel())

    resolved_ks: list[tuple[str, int]] = []
    seen_counts: set[int] = set()
    for raw_k in k_values:
        if str(raw_k).lower() == "all":
            k_int = total_neurons
            label = "all"
        else:
            k_int = max(0, min(int(raw_k), total_neurons))
            label = str(k_int)
        if k_int in seen_counts and label != "all":
            continue
        seen_counts.add(k_int)
        resolved_ks.append((label, k_int))

    sweep: dict[str, Any] = {}
    for label, k_int in resolved_ks:
        keep_by_layer = {L: torch.zeros(inter, dtype=torch.float32) for L in range(n_layers)}
        if k_int > 0:
            for flat_idx in flat_order[:k_int]:
                l_i, n_i = divmod(int(flat_idx), inter)
                keep_by_layer[l_i][n_i] = 1.0
        with topk_preserve_z_det_mask(model, keep_by_layer):
            kl_stats = measure_exact_kl_vs_base(model, kl_items)
            greedy = pb.eval_val_greedy(
                model,
                val_items,
                tokenizer,
                batch_size=int(batch_size),
                cap=int(cap),
                return_sequences=False,
            )
        sweep[label] = {
            "k_kept": int(k_int),
            "accuracy": greedy["accuracy"],
            "correct": greedy["correct"],
            "questions": greedy["questions"],
            "tokens_mean": greedy["tokens_mean"],
            "tokens_median": greedy["tokens_median"],
            "capped": greedy["capped"],
            "style_counts": greedy["style_counts"],
            **kl_stats,
        }
        print(
            f"[D2] K={label:>5s} ({k_int:>6d}n): acc={100*greedy['accuracy']:5.2f}% "
            f"len={greedy['tokens_mean']:5.1f} capped={greedy['capped']:>2d} "
            f"KL_rev={kl_stats['kl_reverse_to_base']:.5f}"
        )

    return {
        "complete": True,
        "ckpt_dir": str(ckpt_dir),
        "concentration": concentration,
        "truncation_sweep": sweep,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_diagnostics(
    cfg: Mapping[str, Any],
    out_dir: Path,
    stages: set[str],
    *,
    k_values: Sequence[int | str] = DEFAULT_K_VALUES,
    batch_size: int = 32,
    cap: int = cg.CAP,
    rank_pool: str | Path | None = None,
    rank_prompts: int = 64,
    force: bool = False,
    model_and_tokenizer: tuple[torch.nn.Module, Any] | None = None,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pb.set_ieee_fp32()
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_and_tokenizer is not None:
        model, tokenizer = model_and_tokenizer
        model.eval()
    else:
        model_dir = Path(cfg["model_dir"])
        print(f"[Phase C Diag] Loading base model ONCE from {model_dir} (FP32 IEEE)...")
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()

    try:
        rm.modules(model)
    except ValueError:
        rm.install(model, rank=1)
    for m in rm.modules(model):
        m.enabled = False

    val_items = pb.load_val_items_generic(cfg["val128_gold_items"])

    # Reuse Phase B shared base val128 greedy stream if available; otherwise generate/cache it.
    base_stream_path = Path(cfg.get("shared_base_stream") or (out_dir / "shared_base_val128_stream.json"))
    if not base_stream_path.is_file():
        print("[Phase C Diag] Generating shared untuned-base val128 stream...")
        with rm.off(model):
            base_greedy = pb.eval_val_greedy(
                model, val_items, tokenizer, batch_size=int(batch_size), cap=int(cap), return_sequences=True
            )
        pb.write_json_atomic(base_stream_path, {
            "base_greedy_summary": {k: v for k, v in base_greedy.items() if k != "sequences"},
            "sequences": base_greedy["sequences"],
        })
    shared_seqs = json.loads(base_stream_path.read_text(encoding="utf-8"))["sequences"]

    results: dict[str, Any] = {}
    if "d1" in stages:
        d1_path = out_dir / "d1_b4b_centered_post_rmsnorm_pr.json"
        if pb._stage_is_complete(d1_path) and not force:
            print(f"[D1] Reusing completed {d1_path}")
            results["d1"] = json.loads(d1_path.read_text(encoding="utf-8"))
        else:
            print("[D1] Running centered + post-RMSNorm PR & exact KL across Dense LoRA arms...")
            res_d1 = run_stage_d1_effective_rank(model, shared_seqs, cfg["dense_adapters"])
            pb.write_json_atomic(d1_path, res_d1)
            results["d1"] = res_d1

    if "d2" in stages:
        d2_path = out_dir / "d2_step32_truncation.json"
        if pb._stage_is_complete(d2_path) and not force:
            print(f"[D2] Reusing completed {d2_path}")
            results["d2"] = json.loads(d2_path.read_text(encoding="utf-8"))
        else:
            ckpt_dir = Path(cfg["step32_ckpt"])
            rank_items = (
                load_rank_items_from_offline_pool(rank_pool, max_prompts=int(rank_prompts))
                if rank_pool is not None
                else None
            )
            print(
                f"[D2] Running Step-32 empirical write-energy ranking "
                f"({'out-of-sample train pool' if rank_items else 'val128'}) & top-K sweep from {ckpt_dir}..."
            )
            res_d2 = run_stage_d2_step32_truncation(
                model,
                tokenizer,
                val_items,
                shared_seqs,
                ckpt_dir,
                rank_items=rank_items,
                k_values=k_values,
                batch_size=int(batch_size),
                cap=int(cap),
            )
            pb.write_json_atomic(d2_path, res_d2)
            results["d2"] = res_d2

    return results


def _parse_k_values(raw: str) -> list[int | str]:
    out: list[int | str] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        out.append("all" if s.lower() == "all" else int(s))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-Phase-C diagnostics (D1: B4b PR+KL, D2: Step-32 top-K truncation).")
    parser.add_argument("--config", default=None, help="Optional JSON overriding DEFAULT_PATHS.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stages", default="d1,d2", help="Comma-separated subset of {d1,d2}.")
    parser.add_argument("--step32-ckpt", default=None, help="Override path to saved step-32 checkpoint dir.")
    parser.add_argument("--shared-base-stream", default=None, help="Optional existing shared_base_val128_stream.json.")
    parser.add_argument("--rank-pool", default=None, help="Optional train-512 offline pool dir/windows.json for out-of-sample D2 neuron ranking.")
    parser.add_argument("--rank-prompts", type=int, default=64, help="Number of train-pool prompts for out-of-sample D2 ranking.")
    parser.add_argument("--k-values", default="0,16,32,64,128,512,2048,all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cap", type=int, default=cg.CAP)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = json.loads(json.dumps(pb.DEFAULT_PATHS))
    arms_step32 = Path(
        "/workspace/neuron-audit/c-attribution/sparse-rewiring-production-offgrpo-scaled-sparse-offgrpo-r1-scaled-s42/"
        "c-attribution/sparse-rewiring/arms/sparse-offgrpo-r1-scaled-s42/checkpoints/checkpoint-32"
    )
    runs_step32 = Path(cfg["offgrpo_sparse_run_dir"]) / "checkpoints" / "checkpoint-32"
    cfg["step32_ckpt"] = str(arms_step32 if arms_step32.exists() or not runs_step32.exists() else runs_step32)
    phase_b_stream = Path("/workspace/neuron-audit/c-attribution/phase-b-causal-suite/shared_base_val128_stream.json")
    if phase_b_stream.is_file():
        cfg["shared_base_stream"] = str(phase_b_stream)
    if args.config:
        overrides = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    if args.step32_ckpt:
        cfg["step32_ckpt"] = args.step32_ckpt
    if args.shared_base_stream:
        cfg["shared_base_stream"] = args.shared_base_stream

    default_train_pool = Path("/workspace/neuron-audit/imports/offline-grpo-v1/runs/offline-grpo/offline-grpo-v1-pool/pool/windows.json")
    resolved_rank_pool = args.rank_pool or (str(default_train_pool) if default_train_pool.is_file() else None)

    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    unknown = stages - {"d1", "d2"}
    if unknown:
        raise SystemExit(f"Unknown stages: {sorted(unknown)}")

    res = run_diagnostics(
        cfg,
        Path(args.out_dir),
        stages,
        k_values=_parse_k_values(args.k_values),
        batch_size=args.batch_size,
        cap=args.cap,
        rank_pool=resolved_rank_pool,
        rank_prompts=args.rank_prompts,
        force=args.force,
    )
    print(json.dumps({k: {"complete": v["complete"], "elapsed_sec": v["elapsed_sec"]} for k, v in res.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
