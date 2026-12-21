"""Shared Phase D utilities: dual scoring, token taxonomy, additive CE/KL decomposition,
deterministic Clean-Gold stripping, sealed RewireMLP frozen-mask/reset helpers,
random-K mask sampling, subspace alignment to L0, exact Mann-Whitney U, and batched FP32 greedy eval.

Designed strictly to match ``tracks/gsm8k-spar/03-phase-d-controls-and-clean-gold/SPEC.md``
without modifying ``pilot_eval/rewire_module.py`` or any sealed Phase A-C modules.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pilot_eval import scoring as sc

# ==============================================================================
# Constants & Regexes
# ==============================================================================

COARSE_CATEGORIES: tuple[str, ...] = ("formatting_delim", "numeric_op", "reasoning_prose")
FINE_CATEGORIES: tuple[str, ...] = (
    "newlines_eos",
    "syntax_markup",
    "digits_only",
    "math_ops",
    "discourse_transitions",
    "reasoning_prose_body",
)

DISCOURSE_WORDS: frozenset[str] = frozenset({
    "step", "first", "second", "third", "next", "then", "now", "so",
    "therefore", "thus", "hence", "finally", "total", "additionally",
    "furthermore", "however", "to", "let", "let's", "since", "because",
    "answer", "final",
})

CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
HASH4_END_RE = re.compile(r"\n*####\s*([^\n]+?)\s*$")
_NUM_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")

_LATEX_RE = re.compile(r"(\\\[|\\\]|\\\(|\\\)|\\boxed|\\frac|\\times|\$\$)")
_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*")
_CALC_STYLE_RE = re.compile(r"<<[^>\n]+=[^>\n]+>>")
_HASH4_STYLE_RE = re.compile(r"####\s*-?\d")
_REP_RE = re.compile(r"(\b\w+\b)(?:\s+\1){7,}", re.IGNORECASE)

CLEAN_CLOSING_CANDIDATES: tuple[str, ...] = (
    "\n\nFinal answer: {ans}",
    "\nTherefore, the answer is {ans}.",
    "\nThe final answer is {ans}.",
)

# Hard-Concrete constants (matching pilot_eval.hard_concrete)
HC_BETA: float = 2.0 / 3.0
HC_GAMMA: float = -0.1
HC_ZETA: float = 1.1
FREEZE_LOG_ALPHA_ON: float = 20.0
FREEZE_LOG_ALPHA_OFF: float = -20.0

DEFAULT_IM_END_ID: int = 151645
DEFAULT_ENDOFTEXT_ID: int = 151643
DEFAULT_CAP: int = 1024


# ==============================================================================
# 1. Precision & Runtime Environment Helpers
# ==============================================================================

def set_strict_fp32() -> None:
    """Enforce deterministic IEEE FP32 (matching sealed Phases A-C evaluations)."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def set_fp32_tf32() -> None:
    """Enable Tensor Core TF32 matrix multiplications while keeping all tensors/storage in FP32."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def runtime_env_info(precision_mode: str) -> dict[str, Any]:
    """Capture exact torch/transformers/GPU provenance recorded in every Phase D JSON."""
    import torch

    try:
        import transformers
        tf_ver = str(transformers.__version__)
    except Exception:
        tf_ver = "unknown"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "torch": str(torch.__version__),
        "transformers": tf_ver,
        "gpu_name": str(gpu_name),
        "precision_mode": str(precision_mode),
    }


def write_json_atomic(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(p)


def write_jsonl_atomic(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        "\n".join(json.dumps(dict(r)) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    tmp.replace(p)


def preflight_check(
    required_paths: Mapping[str, str | Path],
    *,
    require_peft: bool = False,
    allow_transformers_v5: bool = False,
) -> dict[str, Any]:
    """Fast startup preflight: verify required Python packages and every input path exist."""
    import importlib

    versions: dict[str, str] = {}
    missing_pkgs: list[str] = []
    pkgs = ("torch", "safetensors", "transformers") + (("peft",) if require_peft else ())
    for pkg in pkgs:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:
            missing_pkgs.append(f"{pkg} ({exc})")
    if missing_pkgs:
        raise RuntimeError(f"Phase D preflight missing required packages: {', '.join(missing_pkgs)}")

    tf_ver = versions.get("transformers", "unknown")
    if not allow_transformers_v5 and tf_ver != "unknown":
        major_str = tf_ver.split(".", 1)[0]
        if major_str.isdigit() and int(major_str) >= 5:
            raise RuntimeError(
                f"Phase D preflight refused transformers {tf_ver} (>= 5.0); pin transformers<5 or pass --allow-transformers-v5"
            )

    missing_paths: list[str] = []
    for label, p in required_paths.items():
        if p is None or not Path(p).exists():
            missing_paths.append(f"{label}={p}")
    if missing_paths:
        raise FileNotFoundError(
            "Phase D preflight missing required inputs:\n  " + "\n  ".join(missing_paths)
        )
    return versions


def forward_kl_fp64_from_logits(teacher_logits, student_logits):
    """Exact per-token full-vocab Forward KL ``D_KL(P_teacher || P_student)`` in FP64
    from FP32 logits, avoiding FP32 catastrophic cancellation near zero KL.
    """
    import torch.nn.functional as F

    lp_t = F.log_softmax(teacher_logits.double(), dim=-1)
    lp_s = F.log_softmax(student_logits.double(), dim=-1)
    return (lp_t.exp() * (lp_t - lp_s)).sum(dim=-1)


# ==============================================================================
# 2. Dual Scorer: Official flexible-v3 + Gold-Blind True-Math Final-Number Audit
# ==============================================================================

def _to_frac(raw: str) -> Fraction | None:
    s = str(raw).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".,;:!?")
    if not s or s in ("-", ".", "/"):
        return None
    try:
        return Fraction(s)
    except Exception:
        return None


def parse_gold_fraction(gold: Any) -> Fraction:
    if isinstance(gold, (int, float)):
        return Fraction(str(gold))
    s = str(gold).rsplit("####", 1)[-1].strip()
    val = _to_frac(s)
    if val is None:
        raise ValueError(f"Cannot parse gold answer as Fraction: {gold!r}")
    return val


def extract_true_math_last_number(response: str, capped: bool = False) -> dict[str, Any]:
    """Gold-blind final-number extractor (ported verbatim from audit_scoring_all_models.py)."""
    if capped:
        return {"extracted": None, "rule": "capped", "status": "capped"}
    text = response.strip()
    if not text:
        return {"extracted": None, "rule": "empty", "status": "invalid"}

    # 1. Explicit #### marker (last occurrence)
    m_hash = re.findall(r"####\s*\$?\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?)", text)
    if m_hash:
        val = _to_frac(m_hash[-1])
        if val is not None:
            return {"extracted": val, "rule": "hash4", "status": "valid"}

    # 2. Explicit \boxed{...} (last occurrence containing a number)
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    for b in reversed(m_box):
        nums = _NUM_RE.findall(b)
        if nums:
            val = _to_frac(nums[-1])
            if val is not None:
                return {"extracted": val, "rule": "boxed", "status": "valid"}

    # 3. Last number in the final non-empty paragraph (fallback: whole text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for region, rname in [(paras[-1] if paras else text, "last_para_num"), (text, "last_text_num")]:
        nums = _NUM_RE.findall(region)
        if nums:
            val = _to_frac(nums[-1])
            if val is not None:
                return {"extracted": val, "rule": rname, "status": "valid"}

    return {"extracted": None, "rule": "no_number", "status": "invalid"}


def text_style_flags(text: str) -> dict[str, bool]:
    return {
        "latex": bool(_LATEX_RE.search(text)),
        "bold": bool(_BOLD_RE.search(text)),
        "calc_tag": bool(_CALC_STYLE_RE.search(text)),
        "hash4": bool(_HASH4_STYLE_RE.search(text)),
        "repetition_loop": bool(_REP_RE.search(text)),
    }


def score_dual(
    records: Sequence[Mapping[str, Any]],
    *,
    strict_invariants: bool = True,
    min_tokens_mean: float = 0.0,
) -> dict[str, Any]:
    """Score completion records with BOTH official flexible-v3 and gold-blind True-Math.

    Each record requires: ``text`` (or ``response``/``completion``), ``gold``, ``capped`` (bool),
    and ``tokens`` (int, optional — defaults to whitespace token count if omitted).
    """
    n = len(records)
    if n == 0:
        raise ValueError("score_dual requires at least one record")

    v3_ok = 0
    tm_ok = 0
    v3_ok_tm_miss = 0
    capped_n = 0
    lengths: list[int] = []
    style_counts: Counter[str] = Counter()
    v3_invalid_reasons: Counter[str] = Counter()
    per_item: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        text = rec.get("text")
        if text is None:
            text = rec.get("response", rec.get("completion", ""))
        text = str(text)
        capped = bool(rec.get("capped", False))
        gold = parse_gold_fraction(rec["gold"])
        n_tok = int(rec["tokens"]) if "tokens" in rec and rec["tokens"] is not None else len(text.split())

        v3 = sc.extract_gsm8k_flexible_v3(text, capped=capped)
        v3_val = _to_frac(v3["extracted"]) if v3["status"] == "valid" and v3["extracted"] is not None else None
        v3_c = (v3["status"] == "valid" and v3_val == gold)

        tm = extract_true_math_last_number(text, capped=capped)
        tm_c = (tm["status"] == "valid" and tm["extracted"] == gold)

        if v3_c and not tm_c:
            v3_ok_tm_miss += 1
        if v3["status"] != "valid":
            v3_invalid_reasons[str(v3.get("invalid_reason") or "unknown")] += 1

        flags = text_style_flags(text)
        for k, v in flags.items():
            if v:
                style_counts[k] += 1

        v3_ok += int(v3_c)
        tm_ok += int(tm_c)
        capped_n += int(capped)
        lengths.append(n_tok)

        per_item.append({
            "id": rec.get("id", f"item:{idx}"),
            "v3_correct": bool(v3_c),
            "true_math_correct": bool(tm_c),
            "v3_status": v3["status"],
            "v3_invalid_reason": v3.get("invalid_reason"),
            "tm_rule": tm["rule"],
            "capped": capped,
            "tokens": n_tok,
            **flags,
        })

    tokens_mean = float(np.mean(lengths))
    tokens_median = float(np.median(lengths))
    collapsed_control = bool(tokens_mean <= min_tokens_mean)
    invariant_failures: list[str] = []
    if v3_ok_tm_miss != 0:
        invariant_failures.append(f"v3_ok_tm_miss={v3_ok_tm_miss}")
    if collapsed_control:
        invariant_failures.append(f"collapsed_tokens_mean={round(tokens_mean, 4)}<=min({min_tokens_mean})")
    agg: dict[str, Any] = {
        "n": n,
        "v3_correct": int(v3_ok),
        "v3_acc": round(v3_ok / n, 6),
        "true_math_correct": int(tm_ok),
        "true_math_acc": round(tm_ok / n, 6),
        "v3_ok_tm_miss": int(v3_ok_tm_miss),
        "collapsed_control": collapsed_control,
        "invariant_failures": invariant_failures,
        "capped": int(capped_n),
        "tokens_mean": round(tokens_mean, 4),
        "tokens_median": round(tokens_median, 4),
        "calc_tag_rate": round(style_counts["calc_tag"] / n, 6),
        "hash4_rate": round(style_counts["hash4"] / n, 6),
        "latex_rate": round(style_counts["latex"] / n, 6),
        "bold_rate": round(style_counts["bold"] / n, 6),
        "repetition_loops": int(style_counts["repetition_loop"]),
        "v3_invalid_reasons": dict(v3_invalid_reasons),
        "per_item": per_item,
    }
    if strict_invariants and invariant_failures:
        raise AssertionError(f"score_dual invariant failed: {'; '.join(invariant_failures)}")
    return agg


# ==============================================================================
# 3. Two-View Token-Category Taxonomy (SPEC.md §1.2)
# ==============================================================================

def _is_digits_only(tok_str: str) -> bool:
    s = tok_str.strip()
    if not s:
        return False
    return any(ch in "0123456789" for ch in s) and all(ch in "0123456789.," for ch in s)


def _is_math_ops(tok_str: str) -> bool:
    s = tok_str.strip()
    if not s:
        return False
    return all(ch in "+-*/=×÷$%().," for ch in s)


def classify_response_tokens(
    token_ids: Sequence[int],
    token_strs: Sequence[str],
    *,
    special_ids: set[int] | frozenset[int] = frozenset({DEFAULT_IM_END_ID, DEFAULT_ENDOFTEXT_ID}),
) -> list[dict[str, Any]]:
    """Classify each response token into disjoint View A (coarse) and View B (fine) buckets.

    Also attaches ``digit_role`` (for ``digits_only``) and ``occ_tag`` (1st vs repeat ``<<`` / ``\\``).
    """
    if len(token_ids) != len(token_strs):
        raise ValueError(f"token_ids ({len(token_ids)}) and token_strs ({len(token_strs)}) length mismatch")

    out: list[dict[str, Any]] = []
    non_ws_seen = 0
    after_boundary = True  # start of response counts as sentence boundary
    calc_open_count = 0
    backslash_count = 0

    for idx, (tid, raw_s) in enumerate(zip(token_ids, token_strs)):
        is_special = int(tid) in special_ids
        s = raw_s or ""
        stripped = s.strip()

        # --- View A (coarse: exact Phase-B1 3-bucket parity + EOS/special in formatting_delim) ---
        if (
            is_special
            or not s
            or any(ch in s for ch in ("\n", "\r", "\\", "*", "#", "[", "]", "{", "}", ":", "<", ">"))
            or "boxed" in s
            or stripped in ("", "---", "___")
        ):
            coarse = "formatting_delim"
        elif stripped and all(ch in "0123456789.,+-*/=×÷$%()" for ch in stripped):
            coarse = "numeric_op"
        else:
            coarse = "reasoning_prose"

        # --- View B (fine: strict priority order into 6 disjoint buckets) ---
        digit_role: str | None = None
        if is_special or (stripped == "" and ("\n" in s or "\r" in s)):
            fine = "newlines_eos"
        elif (
            any(ch in s for ch in ("\\", "*", "#", "[", "]", "{", "}", "<", ">", ":"))
            or "boxed" in s
            or stripped in ("---", "___")
        ):
            fine = "syntax_markup"
        elif _is_digits_only(s):
            fine = "digits_only"
            # Inspect up to 3 immediately preceding non-whitespace tokens
            prev_non_ws: list[str] = []
            k = idx - 1
            while k >= 0 and len(prev_non_ws) < 3:
                ps = token_strs[k] or ""
                if ps.strip() or ("\n" in ps or "\r" in ps):
                    prev_non_ws.append(ps)
                k -= 1
            if prev_non_ws and ">>" in prev_non_ws[0]:
                digit_role = "post_calc_copy_digit"
            else:
                role = "other_digit"
                for ps in prev_non_ws:
                    if "\n" in ps or "\r" in ps or ">>" in ps:
                        break
                    if "=" in ps:
                        role = "post_equals_digit"
                        break
                digit_role = role
        elif _is_math_ops(s):
            fine = "math_ops"
        elif (non_ws_seen < 2 or after_boundary) and stripped.lower() in DISCOURSE_WORDS:
            fine = "discourse_transitions"
        else:
            fine = "reasoning_prose_body"

        # --- Occurrence tag (Initiation vs Maintenance on << and \) ---
        occ_tag: str | None = None
        if "<<" in s:
            calc_open_count += 1
            occ_tag = "calc_open_1st" if calc_open_count == 1 else "calc_open_repeat"
        elif "\\" in s:
            backslash_count += 1
            occ_tag = "backslash_1st" if backslash_count == 1 else "backslash_repeat"

        # Update boundary tracking for next token
        if stripped:
            non_ws_seen += 1
            after_boundary = stripped.endswith((".", "!", "?"))
        if "\n" in s or "\r" in s:
            after_boundary = True

        out.append({
            "coarse": coarse,
            "fine": fine,
            "digit_role": digit_role,
            "occ_tag": occ_tag,
        })
    return out


# ==============================================================================
# 4. Additive Objective Decomposition & Problem-Level Paired Bootstrap
# ==============================================================================

def _compute_decomposition_block(
    prob_token_counts: np.ndarray,
    prob_dense_sums: np.ndarray,
    prob_sparse_sums: np.ndarray,
    categories: Sequence[str],
    *,
    min_dense_contrib: float = 0.005,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    run_bootstrap: bool = True,
) -> dict[str, Any]:
    """Compute exact additive decomposition + optional problem-level paired bootstrap CIs.

    Array shapes: ``[n_problems, n_categories]`` (float64).
    """
    n_prob, n_cat = prob_token_counts.shape
    total_tokens = float(prob_token_counts.sum())
    if total_tokens <= 0.0:
        raise ValueError("total_tokens must be > 0")

    cat_tok = prob_token_counts.sum(axis=0)
    cat_d_sum = prob_dense_sums.sum(axis=0)
    cat_s_sum = prob_sparse_sums.sum(axis=0)

    total_d_gain = float(cat_d_sum.sum() / total_tokens)
    total_s_gain = float(cat_s_sum.sum() / total_tokens)
    overall_rec = float(cat_s_sum.sum() / cat_d_sum.sum()) if abs(cat_d_sum.sum()) > 1e-12 else None

    # Vectorized problem-level bootstrap
    boot_contrib_d = boot_contrib_s = boot_share_d = boot_rec = None
    if run_bootstrap and n_prob >= 2 and n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        # Process in chunks to keep memory tiny even for B=10,000
        boot_contrib_d = np.empty((n_bootstrap, n_cat), dtype=np.float64)
        boot_contrib_s = np.empty((n_bootstrap, n_cat), dtype=np.float64)
        boot_share_d = np.empty((n_bootstrap, n_cat), dtype=np.float64)
        boot_rec = np.empty((n_bootstrap, n_cat), dtype=np.float64)
        chunk_sz = 1000
        for start in range(0, n_bootstrap, chunk_sz):
            end = min(start + chunk_sz, n_bootstrap)
            idx = rng.integers(0, n_prob, size=(end - start, n_prob))
            # [chunk, n_cat]
            bt_tok = prob_token_counts[idx].sum(axis=1)
            bt_d = prob_dense_sums[idx].sum(axis=1)
            bt_s = prob_sparse_sums[idx].sum(axis=1)
            tot_n = np.maximum(bt_tok.sum(axis=1, keepdims=True), 1.0)
            tot_d = bt_d.sum(axis=1, keepdims=True)
            boot_contrib_d[start:end] = bt_d / tot_n
            boot_contrib_s[start:end] = bt_s / tot_n
            with np.errstate(divide="ignore", invalid="ignore"):
                boot_share_d[start:end] = np.where(np.abs(tot_d) > 1e-12, bt_d / tot_d, np.nan)
                boot_rec[start:end] = np.where(np.abs(bt_d) > 1e-12, bt_s / bt_d, np.nan)

    def _ci(arr: np.ndarray | None, ci_idx: int) -> list[float] | None:
        if arr is None:
            return None
        col = arr[:, ci_idx]
        col = col[np.isfinite(col)]
        if col.size == 0:
            return None
        lo, hi = np.percentile(col, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    table: dict[str, dict[str, Any]] = {}
    sum_cd = 0.0
    sum_cs = 0.0
    for ci, name in enumerate(categories):
        nc = float(cat_tok[ci])
        cd = float(cat_d_sum[ci] / total_tokens)
        cs = float(cat_s_sum[ci] / total_tokens)
        sum_cd += cd
        sum_cs += cs
        share_d = (cd / total_d_gain) if abs(total_d_gain) > 1e-12 else None
        mean_d = (float(cat_d_sum[ci]) / nc) if nc > 0 else 0.0
        mean_s = (float(cat_s_sum[ci]) / nc) if nc > 0 else 0.0

        if cd >= min_dense_contrib:
            recovery = float(cat_s_sum[ci] / cat_d_sum[ci])
            rec_reason = None
            rec_ci = _ci(boot_rec, ci)
        else:
            recovery = None
            rec_reason = f"dense_gain_below_{min_dense_contrib}"
            rec_ci = None

        table[name] = {
            "n_tokens": int(round(nc)),
            "token_share": round(nc / total_tokens, 6),
            "delta_contrib_dense": round(cd, 8),
            "delta_contrib_dense_ci95": _ci(boot_contrib_d, ci),
            "delta_contrib_sparse": round(cs, 8),
            "delta_contrib_sparse_ci95": _ci(boot_contrib_s, ci),
            "share_dense": round(share_d, 6) if share_d is not None else None,
            "share_dense_ci95": _ci(boot_share_d, ci),
            "mean_within_dense": round(mean_d, 8),
            "mean_within_sparse": round(mean_s, 8),
            "recovery": round(recovery, 6) if recovery is not None else None,
            "recovery_ci95": rec_ci,
            "ratio_suppressed_reason": rec_reason,
        }

    # Exact additivity assertions (SPEC.md §2.2)
    if abs(sum_cd - total_d_gain) >= 1e-6:
        raise AssertionError(f"dense additivity violated: {sum_cd} vs {total_d_gain}")
    if abs(sum_cs - total_s_gain) >= 1e-6:
        raise AssertionError(f"sparse additivity violated: {sum_cs} vs {total_s_gain}")

    return {
        "n_problems": int(n_prob),
        "total_tokens": int(round(total_tokens)),
        "delta_total_dense": round(total_d_gain, 8),
        "delta_total_sparse": round(total_s_gain, 8),
        "overall_recovery": round(overall_rec, 6) if overall_rec is not None else None,
        "additivity_err_dense": abs(sum_cd - total_d_gain),
        "additivity_err_sparse": abs(sum_cs - total_s_gain),
        "categories": table,
    }


def aggregate_token_gains(
    problems: Sequence[Mapping[str, Any]],
    *,
    min_dense_contrib: float = 0.005,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    run_bootstrap: bool = True,
) -> dict[str, Any]:
    """Aggregate per-problem per-token gains across coarse, fine, digit_role, and occ_tag views.

    Each element of ``problems`` must have equal-length sequences:
      - ``g_dense``: float per response token (CE mode: L_base - L_dense; KL mode: KL(D || B))
      - ``g_sparse``: float per response token (CE mode: L_base - L_sparse; KL mode: KL(D || B) - KL(D || S))
      - ``tags``: output list of ``classify_response_tokens(...)``
    """
    n_prob = len(problems)
    if n_prob == 0:
        raise ValueError("aggregate_token_gains requires at least one problem")

    def _build_and_run(cats: Sequence[str], extractor, *, strict_partition: bool) -> dict[str, Any]:
        cat_to_i = {c: i for i, c in enumerate(cats)}
        tok_cnt = np.zeros((n_prob, len(cats)), dtype=np.float64)
        d_sum = np.zeros((n_prob, len(cats)), dtype=np.float64)
        s_sum = np.zeros((n_prob, len(cats)), dtype=np.float64)
        for pi, prob in enumerate(problems):
            gd = prob["g_dense"]
            gs = prob["g_sparse"]
            tags = prob["tags"]
            if not (len(gd) == len(gs) == len(tags)):
                raise ValueError(f"problem {pi}: length mismatch gd={len(gd)}, gs={len(gs)}, tags={len(tags)}")
            for d_val, s_val, tinfo in zip(gd, gs, tags):
                key = extractor(tinfo)
                if key is None:
                    if strict_partition:
                        raise ValueError(f"problem {pi}: missing category key")
                    continue
                ci = cat_to_i[key]
                tok_cnt[pi, ci] += 1.0
                d_sum[pi, ci] += float(d_val)
                s_sum[pi, ci] += float(s_val)
        if tok_cnt.sum() == 0:
            return {"n_problems": n_prob, "total_tokens": 0, "categories": {}}
        return _compute_decomposition_block(
            tok_cnt, d_sum, s_sum, cats,
            min_dense_contrib=min_dense_contrib,
            n_bootstrap=n_bootstrap,
            seed=seed,
            run_bootstrap=run_bootstrap,
        )

    digit_cats = ("post_equals_digit", "post_calc_copy_digit", "other_digit")
    occ_cats = ("calc_open_1st", "calc_open_repeat", "backslash_1st", "backslash_repeat")

    return {
        "coarse": _build_and_run(COARSE_CATEGORIES, lambda t: t["coarse"], strict_partition=True),
        "fine": _build_and_run(FINE_CATEGORIES, lambda t: t["fine"], strict_partition=True),
        "digit_roles": _build_and_run(digit_cats, lambda t: t.get("digit_role"), strict_partition=False),
        "occurrence_splits": _build_and_run(occ_cats, lambda t: t.get("occ_tag"), strict_partition=False),
    }


# ==============================================================================
# 5. Deterministic Clean-Gold Counterfactual Builder (SPEC.md §3.1)
# ==============================================================================

def clean_gold_solution(
    text: str,
    mode: Literal["nocalc", "plain"],
    closing_template: str = "\n\nFinal answer: {ans}",
) -> str:
    """Deterministically strip ``<<...>>`` (and optionally replace ``####``) on GSM8K Gold targets."""
    m = HASH4_END_RE.search(text)
    if m is None:
        raise ValueError(f"Missing trailing #### marker in Gold target: {text[-100:]!r}")
    ans = m.group(1).strip()
    body = text[: m.start()]
    body_clean = CALC_TAG_RE.sub("", body)
    body_clean = re.sub(r"[ \t]{2,}", " ", body_clean)
    body_clean = re.sub(r"[ \t]+\n", "\n", body_clean).rstrip()
    if mode == "nocalc":
        return f"{body_clean}\n#### {ans}"
    if mode == "plain":
        return body_clean + closing_template.format(ans=ans)
    raise ValueError(f"Unsupported clean_gold mode: {mode!r}")


def _extract_raw_gold_response(item: Mapping[str, Any], tokenizer: Any | None = None) -> str:
    """Return raw Gold solution text ending in ``#### <ans>``."""
    g = item.get("gold")
    if isinstance(g, str) and "####" in g:
        return g
    if tokenizer is not None and "input_ids" in item and "prompt_tokens" in item:
        resp_ids = list(item["input_ids"])[int(item["prompt_tokens"]) :]
        decoded = tokenizer.decode(resp_ids, skip_special_tokens=True)
        if "####" in decoded:
            return decoded
    raise ValueError(f"Cannot obtain raw Gold response with #### for item {item.get('id')!r}")


def build_clean_gold_items(
    raw_items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    mode: Literal["nocalc", "plain"],
    closing_template: str = "\n\nFinal answer: {ans}",
    eos_token_id: int | None = None,
) -> list[dict[str, Any]]:
    """Build tokenized Clean-Gold training/val items with hard integrity assertions on 100% of rows."""
    cleaned_items: list[dict[str, Any]] = []
    for rec in raw_items:
        raw_gold = _extract_raw_gold_response(rec, tokenizer=tokenizer)
        gold_frac = parse_gold_fraction(raw_gold)
        cleaned = clean_gold_solution(raw_gold, mode=mode, closing_template=closing_template)

        # Hard integrity assertions (SPEC.md §3.1)
        if "<<" in cleaned or ">>" in cleaned:
            raise AssertionError(f"Clean-Gold leak ({rec.get('id')}): calculator tag remains in {cleaned!r}")
        if mode == "plain" and "####" in cleaned:
            raise AssertionError(f"Clean-Gold leak ({rec.get('id')}): #### remains in plain mode: {cleaned!r}")
        tm = extract_true_math_last_number(cleaned, capped=False)
        if tm["status"] != "valid" or tm["extracted"] != gold_frac:
            raise AssertionError(
                f"Clean-Gold answer mismatch ({rec.get('id')}): expected {gold_frac}, got {tm}"
            )

        orig_input_ids = [int(x) for x in rec["input_ids"]]
        p_len = int(rec["prompt_tokens"]) if rec.get("prompt_tokens") is not None else next(
            (i for i, v in enumerate(rec["labels"]) if int(v) != -100), len(orig_input_ids)
        )
        prompt_ids = orig_input_ids[:p_len]

        # Preserve exact trailing EOS presence matching the original item (no extra token drift)
        target_eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        has_eos = target_eos is not None and bool(orig_input_ids) and orig_input_ids[-1] == int(target_eos)
        trail_eos = [int(target_eos)] if has_eos else []

        body_ids = [int(x) for x in tokenizer.encode(cleaned, add_special_tokens=False)]
        resp_ids = body_ids + trail_eos
        full_ids = prompt_ids + resp_ids
        labels = [-100] * p_len + resp_ids

        out_rec = dict(rec)
        out_rec["raw_gold"] = raw_gold
        out_rec["cleaned_gold"] = cleaned
        out_rec["gold"] = raw_gold  # keep official gold string for grading consistency
        out_rec["prompt_ids"] = prompt_ids
        out_rec["prompt_tokens"] = p_len
        out_rec["gold_tokens"] = len(body_ids)  # matches sft.py:53 (excludes EOS)
        out_rec["input_ids"] = full_ids
        out_rec["labels"] = labels
        out_rec["clean_mode"] = mode
        cleaned_items.append(out_rec)

    return cleaned_items


# ==============================================================================
# 6. Thin Frozen-Mask & Reset Helpers for Sealed pilot_eval.rewire_module
# ==============================================================================

@contextlib.contextmanager
def rewire_off(model):
    """Temporarily disable every sealed ``RewireMLP`` module on ``model``."""
    from pilot_eval import rewire_module as rm

    mods = rm.modules(model)
    prev = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m, st in zip(mods, prev):
            m.enabled = st


def set_frozen_binary_mask(model, active_by_layer: Mapping[int, Sequence[int]]) -> None:
    """Lock ``rewire_log_alpha`` to binary +20 / -20 strictly on ``active_by_layer`` on sealed
    ``RewireMLP`` modules, and register a gradient hook so unselected rows of ``rewire_B_{gate,up}``
    remain exact zero even under AdamW weight decay.
    """
    import torch
    from pilot_eval import rewire_module as rm

    rm.set_gate(model, None)
    for mod in rm.modules(model):
        idxs = sorted({int(i) for i in active_by_layer.get(int(mod.layer), ())})
        with torch.no_grad():
            la = torch.full_like(mod.rewire_log_alpha, FREEZE_LOG_ALPHA_OFF, dtype=torch.float32)
            mask_vec = torch.zeros_like(la)
            if idxs:
                idx_t = torch.tensor(idxs, dtype=torch.long, device=la.device)
                la[idx_t] = FREEZE_LOG_ALPHA_ON
                mask_vec[idx_t] = 1.0
            mod.rewire_log_alpha.copy_(la.to(dtype=mod.rewire_log_alpha.dtype))
        mod.rewire_log_alpha.requires_grad_(False)
        mod.rewire_log_alpha.grad = None

        mask_col = mask_vec.unsqueeze(-1)
        for part in ("gate", "up"):
            b = getattr(mod, f"rewire_B_{part}")
            a = getattr(mod, f"rewire_A_{part}")
            b.requires_grad_(len(idxs) > 0)
            a.requires_grad_(len(idxs) > 0)
            if hasattr(b, "_phase_d_hook_handle") and b._phase_d_hook_handle is not None:
                b._phase_d_hook_handle.remove()
            if len(idxs) > 0:
                b._phase_d_hook_handle = b.register_hook(
                    lambda g, mc=mask_col: g * mc.to(device=g.device, dtype=g.dtype)
                )
            else:
                b._phase_d_hook_handle = None
                b.grad = None
                a.grad = None


def reset_rewire_reads(model, *, seed: int = 42) -> None:
    """Re-initialize ``rewire_A_*`` (spec D10: ``N(0, 1)/sqrt(hidden)``, gate then up) and zero
    ``rewire_B_*`` in FP32 on sealed ``RewireMLP`` modules without recreating them.
    """
    import torch
    from pilot_eval import rewire_module as rm

    for mod in rm.modules(model):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(mod.layer))
        with torch.no_grad():
            for part in ("gate", "up"):
                dirs = torch.randn(mod.rank, mod.hidden_size, generator=gen, dtype=torch.float32) / math.sqrt(mod.hidden_size)
                a = getattr(mod, f"rewire_A_{part}")
                b = getattr(mod, f"rewire_B_{part}")
                a.copy_(dirs.to(device=a.device, dtype=torch.float32))
                b.zero_()
                a.grad = None
                b.grad = None


# ==============================================================================
# 7. Random-K Mask Sampler & Exact Mann-Whitney U Test (SPEC.md §4.3, §4.5)
# ==============================================================================

def sample_random_k_mask(
    reference_survivors: Sequence[Mapping[str, Any]],
    down_proj_norms_by_layer: Mapping[int, Sequence[float] | np.ndarray],
    exclude_ids_by_layer: Mapping[int, set[int] | Sequence[int]],
    *,
    tier: Literal["layer_matched", "layer_norm_matched"],
    draw_seed: int,
    norm_tol: float = 0.10,
    widened_norm_tol: float = 0.15,
    min_pool: int = 20,
) -> dict[str, Any]:
    """Deterministically sample a Random-K frozen mask matching layer counts (and optionally norms)."""
    rng = np.random.default_rng(int(draw_seed))
    active_by_layer: dict[int, list[int]] = {}
    ratios: list[float] = []
    widened_count = 0
    nearest_fallback_count = 0

    # Group reference survivors by layer
    by_layer: dict[int, list[Mapping[str, Any]]] = {}
    for s in reference_survivors:
        by_layer.setdefault(int(s["layer"]), []).append(s)

    for L in sorted(by_layer.keys()):
        norms = np.asarray(down_proj_norms_by_layer[L], dtype=np.float64)
        n_inter = norms.shape[0]
        excluded = {int(x) for x in exclude_ids_by_layer.get(L, ())}
        refs = by_layer[L]

        if tier == "layer_matched":
            pool = np.array([j for j in range(n_inter) if j not in excluded], dtype=np.int64)
            if pool.size < len(refs):
                raise ValueError(f"Layer {L}: pool {pool.size} < needed {len(refs)}")
            picked = rng.choice(pool, size=len(refs), replace=False)
            active_by_layer[L] = sorted(int(x) for x in picked)
            for s, j in zip(refs, picked):
                ref_n = float(s.get("v_norm", norms[int(s["idx"])]))
                if ref_n > 0:
                    ratios.append(float(norms[int(j)] / ref_n))
        elif tier == "layer_norm_matched":
            chosen: list[int] = []
            used = set(excluded)
            for s in refs:
                ref_n = float(s.get("v_norm", norms[int(s["idx"])]))
                tol = float(norm_tol)
                cands = np.array(
                    [j for j in range(n_inter) if j not in used and abs(norms[j] - ref_n) <= tol * ref_n],
                    dtype=np.int64,
                )
                if cands.size < min_pool:
                    tol = float(widened_norm_tol)
                    widened_count += 1
                    cands = np.array(
                        [j for j in range(n_inter) if j not in used and abs(norms[j] - ref_n) <= tol * ref_n],
                        dtype=np.int64,
                    )
                if cands.size == 0:
                    # Absolute fallback: nearest available norm (tracked separately from widened_count)
                    avail = np.array([j for j in range(n_inter) if j not in used], dtype=np.int64)
                    j = int(avail[int(np.argmin(np.abs(norms[avail] - ref_n)))])
                    nearest_fallback_count += 1
                else:
                    j = int(rng.choice(cands))
                chosen.append(j)
                used.add(j)
                if ref_n > 0:
                    ratios.append(float(norms[j] / ref_n))
            active_by_layer[L] = sorted(chosen)
        else:
            raise ValueError(f"Unsupported tier: {tier!r}")

    return {
        "tier": tier,
        "draw_seed": int(draw_seed),
        "k_total": sum(len(v) for v in active_by_layer.values()),
        "active_by_layer": active_by_layer,
        "realized_norm_ratio_mean": round(float(np.mean(ratios)), 6) if ratios else None,
        "realized_norm_ratio_min": round(float(np.min(ratios)), 6) if ratios else None,
        "realized_norm_ratio_max": round(float(np.max(ratios)), 6) if ratios else None,
        "widened_count": int(widened_count),
        "nearest_fallback_count": int(nearest_fallback_count),
    }


def exact_mann_whitney_u_pvalue(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    *,
    alternative: Literal["greater", "less", "two-sided"] = "greater",
) -> dict[str, Any]:
    """Exact combinatorial two-sample Mann-Whitney U p-value (zero scipy dependency)."""
    a = [float(x) for x in sample_a]
    b = [float(x) for x in sample_b]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        raise ValueError("Both samples must be non-empty")

    # Compute U_obs (count pairs a_i > b_j + 0.5 ties)
    u_obs = sum((1.0 if x > y else (0.5 if x == y else 0.0)) for x in a for y in b)
    pooled = a + b
    total_comb = math.comb(n1 + n2, n1)

    if total_comb <= 200_000:
        ge = 0
        le = 0
        for idx_a in itertools.combinations(range(n1 + n2), n1):
            set_a = set(idx_a)
            pa = [pooled[i] for i in idx_a]
            pb = [pooled[i] for i in range(n1 + n2) if i not in set_a]
            u = sum((1.0 if x > y else (0.5 if x == y else 0.0)) for x in pa for y in pb)
            if u >= u_obs - 1e-12:
                ge += 1
            if u <= u_obs + 1e-12:
                le += 1
        if alternative == "greater":
            p = ge / total_comb
        elif alternative == "less":
            p = le / total_comb
        elif alternative == "two-sided":
            p = min(1.0, 2.0 * min(ge, le) / total_comb)
        else:
            raise ValueError(alternative)
        method = "exact"
    else:
        # Normal approximation fallback for very large sample sizes
        mu = n1 * n2 / 2.0
        sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
        z = (u_obs - mu) / max(sigma, 1e-12)
        p_gt = 0.5 * math.erfc(z / math.sqrt(2.0))
        p_lt = 0.5 * math.erfc(-z / math.sqrt(2.0))
        p = p_gt if alternative == "greater" else (p_lt if alternative == "less" else min(1.0, 2.0 * min(p_gt, p_lt)))
        method = "normal_approx"

    return {"u_stat": float(u_obs), "n1": n1, "n2": n2, "p_value": round(float(p), 6), "method": method}


# ==============================================================================
# 8. Shared Batched FP32 Greedy Evaluation Helper
# ==============================================================================

def eval_greedy_dual_fp32(
    model,
    items: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 16,
    cap: int = DEFAULT_CAP,
    strict_invariants: bool = False,
    responses_jsonl_path: str | Path | None = None,
) -> dict[str, Any]:
    """Left-padded batched greedy generation + JSONL response archival + dual scoring."""
    import torch
    from pilot_eval import c_attribution_generation as cg

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    model.eval()
    records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            prompts = []
            for it in chunk:
                if "prompt_ids" in it:
                    prompts.append([int(x) for x in it["prompt_ids"]])
                else:
                    prompts.append([int(x) for x in tokenizer.encode(it["prompt"], add_special_tokens=False)])
            gens = cg.greedy(model, prompts, pad_token_id=pad_id, eos_token_id=eos_id, cap=cap)
            for it, prompt_ids, gen in zip(chunk, prompts, gens):
                content_ids = [int(x) for x in gen["content_token_ids"]]
                text = tokenizer.decode(content_ids, skip_special_tokens=True)
                stop_reason = str(gen["stop_reason"])
                capped = stop_reason == "cap"
                records.append({
                    "id": it.get("id", "unknown"),
                    "gold": it["gold"],
                    "prompt_tokens": len(prompt_ids),
                    "tokens": len(content_ids),
                    "stop_reason": stop_reason,
                    "capped": capped,
                    "content_token_ids": content_ids,
                    "text": text,
                })

    if responses_jsonl_path is not None:
        write_jsonl_atomic(responses_jsonl_path, records)

    return score_dual(records, strict_invariants=strict_invariants, min_tokens_mean=10.0 if len(records) >= 16 else 0.0)


def compute_rlens_18probe_stats(
    survivors: Sequence[Mapping[str, Any]],
    down_proj_by_layer: Mapping[int, Any],
    norm_weight,
    w_u,
    rlens_j_by_layer: Mapping[int, Any],
    id_to_str: Sequence[str],
    *,
    final_layer: int = 27,
) -> dict[str, Any]:
    """Compute R-Lens 18-probe formatting max|z| & L19-L27 layer depth share."""
    import torch
    import sys

    nb_dir = str(Path(__file__).resolve().parents[1] / "notebooks")
    if nb_dir not in sys.path:
        sys.path.insert(0, nb_dir)
    import decode_down_proj as ddp

    if not survivors:
        return {"n": 0, "late_hub_frac": 0.0, "mean_max_abs_z": 0.0, "frac_ge_5sigma": 0.0, "per_neuron": []}

    vecs = []
    for s in survivors:
        L = int(s["layer"])
        idx = int(s["idx"])
        v = down_proj_by_layer[L][:, idx].float().cpu()
        if L != final_layer and L in rlens_j_by_layer:
            v = rlens_j_by_layer[L].float().cpu() @ v
        vecs.append(v)
    V = torch.stack(vecs, dim=0)  # [k, d]
    logits = (V * norm_weight.float().cpu().unsqueeze(0)) @ w_u.float().cpu().T  # [k, vocab]
    probes = ddp.compute_probe_zscores({"rlens": logits}, list(id_to_str))
    zmat = np.asarray(probes["zscores"]["rlens"], dtype=np.float64)  # [k, 18]
    cols = [c["name"] for c in probes["columns"]]
    per_n = []
    max_abs_list = []
    late_n = 0
    for i, s in enumerate(survivors):
        row = zmat[i]
        best_c = int(np.argmax(np.abs(row)))
        m_abs = float(abs(row[best_c]))
        max_abs_list.append(m_abs)
        is_late = int(s["layer"]) >= 19
        late_n += int(is_late)
        per_n.append({
            "layer": int(s["layer"]),
            "idx": int(s["idx"]),
            "max_abs_z": round(m_abs, 3),
            "signed_z": round(float(row[best_c]), 3),
            "top_probe": cols[best_c],
        })
    return {
        "n": len(survivors),
        "late_hub_count": late_n,
        "late_hub_frac": round(late_n / len(survivors), 4),
        "mean_max_abs_z": round(float(np.mean(max_abs_list)), 3),
        "frac_ge_5sigma": round(sum(1 for x in max_abs_list if x >= 5.0) / len(max_abs_list), 4),
        "per_neuron": per_n,
    }


def _to_numpy_f64(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float64, copy=False)
    if hasattr(arr, "detach"):
        return arr.detach().double().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


def _principal_angle_stats(mat_cand: np.ndarray, mat_l0: np.ndarray) -> dict[str, Any]:
    """Compute principal-angle cosines & subspace projection energy of ``mat_l0`` into ``mat_cand``.

    Both inputs have shape ``[k, d_model]`` (float64).
    """
    if mat_cand.shape[0] == 0 or mat_l0.shape[0] == 0:
        return {
            "cos_theta1": 0.0,
            "cos_mean": 0.0,
            "cos_spectrum": [],
            "subspace_proj_l0_into_cand": 0.0,
            "rank_cand": int(mat_cand.shape[0]),
            "rank_l0": int(mat_l0.shape[0]),
        }
    q_cand, r_cand = np.linalg.qr(mat_cand.T, mode="reduced")
    q_l0, r_l0 = np.linalg.qr(mat_l0.T, mode="reduced")
    tol = 1e-10
    keep_c = np.abs(np.diag(r_cand)) > tol
    keep_l = np.abs(np.diag(r_l0)) > tol
    q_cand = q_cand[:, keep_c]
    q_l0 = q_l0[:, keep_l]
    if q_cand.shape[1] == 0 or q_l0.shape[1] == 0:
        return {
            "cos_theta1": 0.0,
            "cos_mean": 0.0,
            "cos_spectrum": [],
            "subspace_proj_l0_into_cand": 0.0,
            "rank_cand": int(q_cand.shape[1]),
            "rank_l0": int(q_l0.shape[1]),
        }
    sv = np.clip(np.linalg.svd(q_cand.T @ q_l0, compute_uv=False), 0.0, 1.0)
    proj_energy = float(np.sum(sv ** 2) / max(q_l0.shape[1], 1))
    return {
        "cos_theta1": round(float(sv[0]), 6),
        "cos_mean": round(float(np.mean(sv)), 6),
        "cos_spectrum": [round(float(x), 6) for x in sv],
        "subspace_proj_l0_into_cand": round(proj_energy, 6),
        "rank_cand": int(q_cand.shape[1]),
        "rank_l0": int(q_l0.shape[1]),
    }


def compute_subspace_alignment_to_l0(
    candidate_survivors: Sequence[Mapping[str, Any]],
    l0_survivors: Sequence[Mapping[str, Any]],
    down_proj_by_layer: Mapping[int, Any],
    rlens_j_by_layer: Mapping[int, Any] | None = None,
    *,
    final_layer: int = 27,
) -> dict[str, Any]:
    """Compute raw ``down_proj`` and optional R-Lens principal-angle alignment between
    a candidate neuron set (e.g., Random-K draw) and an L0 survivor set.
    """
    downs_np = {int(L): _to_numpy_f64(w) for L, w in down_proj_by_layer.items()}
    j_np = (
        {int(L): _to_numpy_f64(j) for L, j in rlens_j_by_layer.items()}
        if rlens_j_by_layer is not None
        else None
    )

    def _gather(items: Sequence[Mapping[str, Any]], *, transport: bool) -> np.ndarray:
        rows = []
        for s in items:
            L = int(s["layer"])
            idx = int(s["idx"])
            v = downs_np[L][:, idx]
            if transport and j_np is not None and L != final_layer and L in j_np:
                v = j_np[L] @ v
            rows.append(v)
        if not rows:
            d = next(iter(downs_np.values())).shape[0]
            return np.zeros((0, d), dtype=np.float64)
        return np.stack(rows, axis=0)

    raw_stats = _principal_angle_stats(
        _gather(candidate_survivors, transport=False),
        _gather(l0_survivors, transport=False),
    )
    out: dict[str, Any] = {
        "raw_cos_theta1": raw_stats["cos_theta1"],
        "raw_cos_mean": raw_stats["cos_mean"],
        "raw_cos_spectrum": raw_stats["cos_spectrum"],
        "raw_subspace_proj_l0_into_cand": raw_stats["subspace_proj_l0_into_cand"],
        "raw_rank_cand": raw_stats["rank_cand"],
        "raw_rank_l0": raw_stats["rank_l0"],
    }
    if j_np is not None:
        rl_stats = _principal_angle_stats(
            _gather(candidate_survivors, transport=True),
            _gather(l0_survivors, transport=True),
        )
        out.update({
            "rlens_cos_theta1": rl_stats["cos_theta1"],
            "rlens_cos_mean": rl_stats["cos_mean"],
            "rlens_cos_spectrum": rl_stats["cos_spectrum"],
            "rlens_subspace_proj_l0_into_cand": rl_stats["subspace_proj_l0_into_cand"],
            "rlens_rank_cand": rl_stats["rank_cand"],
            "rlens_rank_l0": rl_stats["rank_l0"],
        })
    else:
        out.update({
            "rlens_cos_theta1": None,
            "rlens_cos_mean": None,
            "rlens_cos_spectrum": None,
            "rlens_subspace_proj_l0_into_cand": None,
            "rlens_rank_cand": None,
            "rlens_rank_l0": None,
        })
    return out


def load_items_or_sequences(path: str | Path) -> list[dict[str, Any]]:
    """Load items from .jsonl, raw JSON list, dict['items'], or dict['sequences']
    (e.g. Phase B's shared_base_val128_stream.json).
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict):
            if isinstance(raw.get("items"), list):
                items = raw["items"]
            elif isinstance(raw.get("sequences"), list):
                items = raw["sequences"]
            else:
                raise ValueError(f"{path}: expected 'items' or 'sequences' list in JSON object (keys={sorted(raw.keys())})")
        else:
            raise ValueError(f"{path}: expected JSON list or dict")
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected non-empty list of items")
    out: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        rec = dict(it)
        rec.setdefault("id", f"item:{idx}")
        if "input_ids" in rec:
            rec["input_ids"] = [int(x) for x in rec["input_ids"]]
        if "labels" in rec:
            rec["labels"] = [int(x) for x in rec["labels"]]
        out.append(rec)
    return out
