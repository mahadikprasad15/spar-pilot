#!/usr/bin/env python3
"""Zero-GPU CPU behavioral analysis of full GSM8K test-1319 responses (Astra Experiments A, B, C).

Implements:
  - Deterministic 1,319-question GSM8K feature builder (matching Astra's 14 CSV columns PLUS
    sequential DAG dependency depth ``dep_depth``, conceptual/linguistic complexity, and
    mutually-exclusive MathFish-inspired math tiers). Accepts optional ``--features-csv`` override.
  - Experiment A: Full behavioral transition matrix vs ``base`` (Fixes, Regressions, Net pp,
    Total Flip Rate, Wrong -> Different Wrong, exact answer agreement).
  - Experiment B: Pre-registered subgroup & complexity slicing across all 4 axes:
      (1) Step complexity (``no_tags``, ``1-2``, ``3-4``, ``5+``, plus Liu et al. ``<=4`` vs ``5+``)
      (2) Math composition (standalone flags + clubbed mutually-exclusive tiers)
      (3) 2D entanglement cross-tabs (``steps x %`` and ``steps x div``) + joint OLS/LPM
          interaction regression with HC1 heteroskedasticity-robust SEs
      (4) Refined 4-axis complexity (arithmetic workload ``tagged_binary_ops``, DAG sequential
          dependency depth ``dep_depth``, conceptual complexity, linguistic complexity)
      Every slice reports raw ΔAcc, opportunity-normalized Fix/Break rates, interaction
      H = Δ_high - Δ_low with paired bootstrap 95% CIs, and Benjamini-Hochberg FDR q-values.
  - Experiment C: Learned (``Reset-L0``) vs Random (``m0..m7``) behavioral fidelity to Dense:
      Dense fix retention, Dense regression reproduction, EXACT wrong-answer agreement on
      Dense-changed questions, exact final-answer agreement, Cohen's kappa, flip-set Jaccard,
      directional flip agreement, response-length delta correlation, intermediate arithmetic-op
      overlap, and exact two-sample Mann-Whitney U tests (2 vs 8).
  - Cohort150 composition audit & 10,000-draw exact uniform resampling on observed outcomes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import phase_d_common as pdc  # noqa: E402
from pilot_eval import phase_e_common as pec  # noqa: E402

CALC_TAG_RE = re.compile(r"<<([^<>]*)>>")
OP_RE = re.compile(r"[+\-*/]")
# Match numbers with optional leading decimal (.5) and thousands commas; unary minus handled contextually.
NUM_TOKEN_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")
EXPR_NUM_RE = re.compile(r"(?:(?<=^)|(?<=[+\-*/(=,\s]))-(?:\s*)(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)|(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")
FRAC_RE = re.compile(r"\b\d+/\d+\b")
DEC_RE = re.compile(r"(?:\b\d+\.\d+|\B\.\d+)\b")
EQ_EXPR_RE = re.compile(r"((?:(?<=^)|(?<=[+\-*/(=,\s]))-?(?:\d+(?:\.\d+)?|\.\d+)|(?:\d+(?:\.\d+)?|\.\d+))\s*([+\-*/])\s*(-?(?:\d+(?:\.\d+)?|\.\d+))")
SENT_SPLIT_RE = re.compile(r"[.!?]+")

COMPARATIVE_PHRASE_RE = re.compile(
    r"\b(twice|thrice|half|quarter|third|more than|less than|fewer than|times as|altogether|"
    r"remaining|left over|after a \d+%|discount|ratio|average|mean|per )\b",
    re.IGNORECASE,
)


def _norm_num_str(s: str) -> str | None:
    s_clean = re.sub(r"\s+", "", str(s))
    f = pdc._to_frac(s_clean)
    if f is None:
        return None
    if f.denominator == 1:
        return str(f.numerator)
    return f"{float(f):.6g}"


def _extract_expr_numbers(expr: str) -> set[str]:
    """Extract numeric operands from an arithmetic expression without turning binary subtraction
    (e.g. ``25-5``) into a negative operand ``-5``. Unary minus is preserved only at expression
    start or immediately following an operator or ``(``.
    """
    s = re.sub(r"\s+", "", expr)
    out: set[str] = set()
    i = 0
    n = len(s)
    prev_is_value = False
    while i < n:
        ch = s[i]
        sign = ""
        if ch == "-" and not prev_is_value:
            sign = "-"
            i += 1
        m = NUM_TOKEN_RE.match(s, i)
        if m:
            norm = _norm_num_str(sign + m.group(0))
            if norm is not None:
                out.add(norm)
            i = m.end()
            prev_is_value = True
        else:
            if sign:
                prev_is_value = False
                continue
            prev_is_value = ch == ")"
            i += 1
    return out


def _normalize_text_for_ops(text: str) -> str:
    """Normalize common math/currency notation (``$``, commas, ``\\times``, ``\\div``, ``×``, ``÷``)
    so intermediate arithmetic-op Jaccard measures operations rather than formatting style.
    """
    t = text.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    t = t.replace("×", "*").replace("÷", "/")
    # Strip currency symbol directly before numbers ($5 -> 5) and thousands commas (1,200 -> 1200)
    t = re.sub(r"\$(?=\s*-?(?:\d|\.\d))", "", t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    # Normalize spaced ' x ' between numbers to '*'
    t = re.sub(r"(?<=\d)\s+[xX]\s+(?=-?(?:\d|\.\d))", " * ", t)
    return t


def compute_dag_dependency_depth(gold_solution: str) -> int:
    """Compute longest sequential dependency chain across ``<<lhs=rhs>>`` calculator tags.

    Edge j -> k exists if step k's LHS references the numerical result (RHS) of an earlier
    step j < k. Returns 0 if no tags, >= 1 if at least one tag.
    """
    tags = CALC_TAG_RE.findall(gold_solution)
    if not tags:
        return 0
    rhs_vals: list[str | None] = []
    lhs_nums: list[set[str]] = []
    for raw in tags:
        if "=" in raw:
            lhs, rhs = raw.rsplit("=", 1)
        else:
            lhs, rhs = raw, ""
        lhs_set = _extract_expr_numbers(lhs)
        rhs_norm = _norm_num_str(rhs)
        lhs_nums.append(lhs_set)
        rhs_vals.append(rhs_norm)

    n = len(tags)
    dp = [1] * n
    for k in range(n):
        for j in range(k):
            rv = rhs_vals[j]
            if rv is not None and rv in lhs_nums[k]:
                if dp[j] + 1 > dp[k]:
                    dp[k] = dp[j] + 1
    return max(dp)


def extract_question_features(idx: int, question: str, gold_solution: str) -> dict[str, Any]:
    """Extract all 14 Astra CSV columns + DAG dep_depth + conceptual/linguistic/clubbed features."""
    q_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()
    q_words = len(question.split())
    tags = CALC_TAG_RE.findall(gold_solution)
    n_tags = len(tags)
    if n_tags == 0:
        tag_group = "no_tags"
    elif n_tags <= 2:
        tag_group = "tags_1_2"
    elif n_tags <= 4:
        tag_group = "tags_3_4"
    else:
        tag_group = "tags_5_plus"

    add_c = sub_c = mul_c = div_c = 0
    any_multi_op = 0
    any_dec_lhs = 0
    for raw in tags:
        lhs = raw.rsplit("=", 1)[0] if "=" in raw else raw
        # Strip leading unary minus before counting binary ops
        lhs_clean = re.sub(r"^\s*-", "", lhs)
        ops = OP_RE.findall(lhs_clean)
        if len(ops) >= 2:
            any_multi_op = 1
        for op in ops:
            if op == "+":
                add_c += 1
            elif op == "-":
                sub_c += 1
            elif op == "*":
                mul_c += 1
            elif op == "/":
                div_c += 1
        if DEC_RE.search(lhs):
            any_dec_lhs = 1

    bin_ops = add_c + sub_c + mul_c + div_c
    q_pct = int("%" in question or "percent" in question.lower())
    q_frac = int(bool(FRAC_RE.search(question)))
    q_dec = int(bool(DEC_RE.search(question)))
    q_dollar = int("$" in question)
    dep_depth = compute_dag_dependency_depth(gold_solution)

    # Conceptual & linguistic complexity features
    n_sentences = max(1, len([s for s in SENT_SPLIT_RE.split(question.strip()) if s.strip()]))
    n_q_numbers = len(NUM_TOKEN_RE.findall(question))
    has_comparative = int(bool(COMPARATIVE_PHRASE_RE.search(question)))

    # Mutually-exclusive clubbed math skill tier (inspired by MathFish)
    if n_tags == 0:
        math_tier = "implicit_no_tags"
    elif q_pct or q_frac or q_dec or any_dec_lhs:
        math_tier = "proportional_rational"
    elif mul_c > 0 or div_c > 0:
        math_tier = "integer_multiplicative"
    else:
        math_tier = "pure_additive"

    if bin_ops == 0:
        ops_group = "ops_0"
    elif bin_ops <= 2:
        ops_group = "ops_1_2"
    elif bin_ops <= 4:
        ops_group = "ops_3_4"
    else:
        ops_group = "ops_5_plus"

    if dep_depth == 0:
        depth_group = "depth_0"
    elif dep_depth <= 2:
        depth_group = "depth_1_2"
    elif dep_depth <= 4:
        depth_group = "depth_3_4"
    else:
        depth_group = "depth_5_plus"

    return {
        "test_index_0based": int(idx),
        "id": f"gsm8k:test:{idx}",
        "question_sha256_utf8": q_hash,
        "question_words": q_words,
        "calculator_tags": n_tags,
        "tag_group": tag_group,
        "tagged_binary_ops": bin_ops,
        "tagged_add": add_c,
        "tagged_sub": sub_c,
        "tagged_mul": mul_c,
        "tagged_div": div_c,
        "any_multi_op_tag": any_multi_op,
        "any_decimal_in_tag_lhs": any_dec_lhs,
        "question_percent_marker": q_pct,
        "question_numeric_fraction": q_frac,
        "question_decimal": q_dec,
        "question_dollar_sign": q_dollar,
        # Extended refined-complexity features (Astra §2)
        "dep_depth": dep_depth,
        "depth_group": depth_group,
        "ops_group": ops_group,
        "math_tier": math_tier,
        "n_sentences": n_sentences,
        "n_question_numbers": n_q_numbers,
        "has_comparative_phrase": has_comparative,
        "has_div": int(div_c > 0),
        "has_mul": int(mul_c > 0),
        "has_add": int(add_c > 0),
        "has_sub": int(sub_c > 0),
        "is_long_5plus": int(n_tags >= 5),
    }


def load_features_from_csv(csv_path: str | Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["test_index_0based"])
            qid = f"gsm8k:test:{idx}"
            rec: dict[str, Any] = {"id": qid}
            for k, v in row.items():
                if k in ("question_sha256_utf8", "tag_group"):
                    rec[k] = v
                else:
                    rec[k] = int(v)
            bin_ops = rec["tagged_binary_ops"]
            rec["ops_group"] = "ops_0" if bin_ops == 0 else ("ops_1_2" if bin_ops <= 2 else ("ops_3_4" if bin_ops <= 4 else "ops_5_plus"))
            rec["has_div"] = int(rec["tagged_div"] > 0)
            rec["has_mul"] = int(rec["tagged_mul"] > 0)
            rec["has_add"] = int(rec["tagged_add"] > 0)
            rec["has_sub"] = int(rec["tagged_sub"] > 0)
            rec["is_long_5plus"] = int(rec["calculator_tags"] >= 5)
            if rec["calculator_tags"] == 0:
                rec["math_tier"] = "implicit_no_tags"
            elif rec["question_percent_marker"] or rec["question_numeric_fraction"] or rec["question_decimal"] or rec["any_decimal_in_tag_lhs"]:
                rec["math_tier"] = "proportional_rational"
            elif rec["tagged_mul"] > 0 or rec["tagged_div"] > 0:
                rec["math_tier"] = "integer_multiplicative"
            else:
                rec["math_tier"] = "pure_additive"
            out[qid] = rec
    return out


def load_model_records(model_dir: Path) -> dict[str, dict[str, Any]]:
    """Load per-question extracted True-Math answer, correctness, v3 correctness, length, and ops."""
    sum_p = model_dir / "summary.json"
    resp_p = model_dir / "responses.jsonl"
    if not sum_p.is_file():
        raise FileNotFoundError(f"Missing summary.json in {model_dir}")
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for row in summary.get("per_item", []):
        qid = str(row["id"])
        by_id[qid] = {
            "id": qid,
            "tm": int(bool(row["true_math_correct"])),
            "v3": int(bool(row["v3_correct"])),
            "tokens": int(row["tokens"]),
            "capped": bool(row.get("capped", False)),
            "extracted": None,
            "ops_set": set(),
            "gold": None,
            "text": None,
        }
    if resp_p.is_file():
        for line in resp_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            qid = str(r["id"])
            if qid not in by_id:
                continue
            text = str(r.get("text", ""))
            tm = pdc.extract_true_math_last_number(text, capped=bool(r.get("capped", False)))
            by_id[qid]["extracted"] = str(tm["extracted"]) if tm["extracted"] is not None else None
            by_id[qid]["gold"] = r.get("gold")
            by_id[qid]["text"] = text
            norm_text = _normalize_text_for_ops(text)
            ops = set()
            for a, op, b in EQ_EXPR_RE.findall(norm_text):
                na, nb = _norm_num_str(a), _norm_num_str(b)
                if na is not None and nb is not None:
                    ops.add(f"{na}{op}{nb}")
            by_id[qid]["ops_set"] = ops
    return by_id


def benjamini_hochberg(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    running = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        running = min(running, pvals[idx] * m / rank)
        q[idx] = round(float(min(1.0, running)), 6)
    return q


def _bootstrap_diff_ci(
    diff_high: np.ndarray,
    diff_low: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unpaired-group question-level bootstrap for interaction H = mean(diff_high) - mean(diff_low)."""
    n_h, n_l = len(diff_high), len(diff_low)
    obs = float(diff_high.mean() - diff_low.mean()) if (n_h > 0 and n_l > 0) else 0.0
    if n_h < 2 or n_l < 2:
        return {"H_pp": round(100.0 * obs, 3), "ci95_pp": None, "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    ih = rng.integers(0, n_h, size=(n_boot, n_h))
    il = rng.integers(0, n_l, size=(n_boot, n_l))
    boots = diff_high[ih].mean(axis=1) - diff_low[il].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided bootstrap p via sign-test / studentized normal approx
    se = float(boots.std(ddof=1))
    z = abs(obs) / max(se, 1e-12)
    p_2s = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "H_pp": round(100.0 * obs, 3),
        "se_pp": round(100.0 * se, 3),
        "ci95_pp": [round(100.0 * float(lo), 3), round(100.0 * float(hi), 3)],
        "p_two_sided": round(p_2s, 6),
    }


def _ols_hc1(X: np.ndarray, y: np.ndarray, names: Sequence[str]) -> dict[str, dict[str, float]]:
    """OLS with HC1 heteroskedasticity-robust standard errors (zero statsmodels dependency)."""
    n, p = X.shape
    if n <= p + 1:
        return {}
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = (X * (resid ** 2)[:, None]).T @ X
    cov = (n / max(n - p, 1)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        t = float(beta[j] / se[j])
        pval = float(math.erfc(abs(t) / math.sqrt(2.0)))
        out[name] = {
            "coef_pp": round(100.0 * float(beta[j]), 3),
            "se_pp": round(100.0 * float(se[j]), 3),
            "z": round(t, 3),
            "p_two_sided": round(pval, 6),
        }
    return out


def compute_exp_a_transitions(
    qids: Sequence[str],
    base_recs: Mapping[str, Mapping[str, Any]],
    model_recs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(qids)
    fixes = regs = both_ok = both_wrong = wrong_diff = exact_ans_agree = 0
    len_deltas: list[int] = []
    for q in qids:
        b, m = base_recs[q], model_recs[q]
        bt, mt = b["tm"], m["tm"]
        if bt == 0 and mt == 1:
            fixes += 1
        elif bt == 1 and mt == 0:
            regs += 1
        elif bt == 1 and mt == 1:
            both_ok += 1
        else:
            both_wrong += 1
            if b["extracted"] is not None and m["extracted"] is not None and b["extracted"] != m["extracted"]:
                wrong_diff += 1
        if b["extracted"] is not None and m["extracted"] is not None and b["extracted"] == m["extracted"]:
            exact_ans_agree += 1
        len_deltas.append(m["tokens"] - b["tokens"])

    base_wrong = fixes + both_wrong
    base_right = regs + both_ok
    return {
        "n": n,
        "base_tm_acc": round(base_right / max(n, 1), 6),
        "model_tm_acc": round((both_ok + fixes) / max(n, 1), 6),
        "net_pp": round(100.0 * (fixes - regs) / max(n, 1), 3),
        "fixes": fixes,
        "regressions": regs,
        "both_correct": both_ok,
        "both_wrong": both_wrong,
        "total_flips": fixes + regs,
        "flip_rate_pct": round(100.0 * (fixes + regs) / max(n, 1), 3),
        "wrong_to_different_wrong": wrong_diff,
        "fix_rate_opp_norm": round(fixes / max(base_wrong, 1), 6),
        "break_rate_opp_norm": round(regs / max(base_right, 1), 6),
        "exact_answer_agree_with_base_pct": round(100.0 * exact_ans_agree / max(n, 1), 3),
        "mean_len_delta": round(float(np.mean(len_deltas)), 2),
    }


def _slice_stats(
    qids_sub: Sequence[str],
    base_recs: Mapping[str, Mapping[str, Any]],
    model_recs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(qids_sub)
    if n == 0:
        return {"n": 0}
    b_tm = np.array([base_recs[q]["tm"] for q in qids_sub], dtype=np.float64)
    m_tm = np.array([model_recs[q]["tm"] for q in qids_sub], dtype=np.float64)
    fixes = int(((b_tm == 0) & (m_tm == 1)).sum())
    regs = int(((b_tm == 1) & (m_tm == 0)).sum())
    b_wrong = int((b_tm == 0).sum())
    b_right = int((b_tm == 1).sum())
    b_len = float(np.mean([base_recs[q]["tokens"] for q in qids_sub]))
    m_len = float(np.mean([model_recs[q]["tokens"] for q in qids_sub]))
    return {
        "n": n,
        "base_acc": round(float(b_tm.mean()), 6),
        "model_acc": round(float(m_tm.mean()), 6),
        "delta_pp": round(100.0 * float((m_tm - b_tm).mean()), 3),
        "fixes": fixes,
        "regressions": regs,
        "fix_rate": round(fixes / max(b_wrong, 1), 6) if b_wrong > 0 else None,
        "break_rate": round(regs / max(b_right, 1), 6) if b_right > 0 else None,
        "base_len": round(b_len, 1),
        "model_len": round(m_len, 1),
        "len_delta": round(m_len - b_len, 1),
    }


def compute_exp_b_subgroups(
    qids: Sequence[str],
    features: Mapping[str, Mapping[str, Any]],
    base_recs: Mapping[str, Mapping[str, Any]],
    model_recs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Run all 4 Experiment B axes: step count, math composition, entanglement + OLS, 4-axis complexity."""
    diff_by_q = {q: float(model_recs[q]["tm"] - base_recs[q]["tm"]) for q in qids}
    q_words_arr = np.array([features[q]["question_words"] for q in qids], dtype=np.float64)
    q25, q50, q75 = np.percentile(q_words_arr, [25, 50, 75])

    def _word_q(w: int) -> str:
        if w <= q25:
            return "Q1_short"
        if w <= q50:
            return "Q2_med_short"
        if w <= q75:
            return "Q3_med_long"
        return "Q4_long"

    groupings: dict[str, dict[str, list[str]]] = {
        "1_step_complexity": {},
        "1b_liu_split": {"steps_le_4": [], "steps_5_plus": []},
        "2a_math_clubbed_tiers": {},
        "2b_math_standalone": {
            "pct_yes": [], "pct_no": [],
            "div_yes": [], "div_no": [],
            "frac_yes": [], "frac_no": [],
            "dec_yes": [], "dec_no": [],
            "multi_op_yes": [], "multi_op_no": [],
            "dollar_yes": [], "dollar_no": [],
        },
        "3_entanglement_steps_x_pct": {},
        "3b_entanglement_steps_x_div": {},
        "4a_workload_binary_ops": {},
        "4b_linguistic_word_quartiles": {},
    }
    has_dep = all("dep_depth" in features[q] for q in qids)
    if has_dep:
        groupings["4c_sequential_dag_depth"] = {}

    for q in qids:
        f = features[q]
        tg = f["tag_group"]
        groupings["1_step_complexity"].setdefault(tg, []).append(q)
        groupings["1b_liu_split"]["steps_5_plus" if f["calculator_tags"] >= 5 else "steps_le_4"].append(q)
        groupings["2a_math_clubbed_tiers"].setdefault(f["math_tier"], []).append(q)
        groupings["2b_math_standalone"]["pct_yes" if f["question_percent_marker"] else "pct_no"].append(q)
        groupings["2b_math_standalone"]["div_yes" if f["has_div"] else "div_no"].append(q)
        groupings["2b_math_standalone"]["frac_yes" if f["question_numeric_fraction"] else "frac_no"].append(q)
        groupings["2b_math_standalone"]["dec_yes" if (f["question_decimal"] or f["any_decimal_in_tag_lhs"]) else "dec_no"].append(q)
        groupings["2b_math_standalone"]["multi_op_yes" if f["any_multi_op_tag"] else "multi_op_no"].append(q)
        groupings["2b_math_standalone"]["dollar_yes" if f["question_dollar_sign"] else "dollar_no"].append(q)

        if tg != "no_tags":
            pk = f"{tg}__pct_{'yes' if f['question_percent_marker'] else 'no'}"
            dk = f"{tg}__div_{'yes' if f['has_div'] else 'no'}"
            groupings["3_entanglement_steps_x_pct"].setdefault(pk, []).append(q)
            groupings["3b_entanglement_steps_x_div"].setdefault(dk, []).append(q)

        groupings["4a_workload_binary_ops"].setdefault(f["ops_group"], []).append(q)
        groupings["4b_linguistic_word_quartiles"].setdefault(_word_q(f["question_words"]), []).append(q)
        if has_dep:
            groupings["4c_sequential_dag_depth"].setdefault(f["depth_group"], []).append(q)

    slices_out: dict[str, dict[str, Any]] = {}
    for gname, buckets in groupings.items():
        slices_out[gname] = {b: _slice_stats(qs, base_recs, model_recs) for b, qs in sorted(buckets.items())}

    # Pre-registered interaction contrasts H = Δ_high - Δ_low with BH-FDR control
    contrast_specs: list[tuple[str, list[str], list[str]]] = [
        ("steps_5plus_vs_1_2", groupings["1_step_complexity"].get("tags_5_plus", []), groupings["1_step_complexity"].get("tags_1_2", [])),
        ("liu_5plus_vs_le4", groupings["1b_liu_split"]["steps_5_plus"], groupings["1b_liu_split"]["steps_le_4"]),
        ("ops_5plus_vs_1_2", groupings["4a_workload_binary_ops"].get("ops_5_plus", []), groupings["4a_workload_binary_ops"].get("ops_1_2", [])),
        ("pct_yes_vs_no", groupings["2b_math_standalone"]["pct_yes"], groupings["2b_math_standalone"]["pct_no"]),
        ("div_yes_vs_no", groupings["2b_math_standalone"]["div_yes"], groupings["2b_math_standalone"]["div_no"]),
        ("frac_yes_vs_no", groupings["2b_math_standalone"]["frac_yes"], groupings["2b_math_standalone"]["frac_no"]),
        ("multi_op_yes_vs_no", groupings["2b_math_standalone"]["multi_op_yes"], groupings["2b_math_standalone"]["multi_op_no"]),
        ("words_Q4_vs_Q1", groupings["4b_linguistic_word_quartiles"].get("Q4_long", []), groupings["4b_linguistic_word_quartiles"].get("Q1_short", [])),
        ("steps_5plus_vs_1_2_within_non_pct",
         groupings["3_entanglement_steps_x_pct"].get("tags_5_plus__pct_no", []),
         groupings["3_entanglement_steps_x_pct"].get("tags_1_2__pct_no", [])),
    ]
    if has_dep:
        contrast_specs.append((
            "dag_depth_5plus_vs_1_2",
            groupings["4c_sequential_dag_depth"].get("depth_5_plus", []),
            groupings["4c_sequential_dag_depth"].get("depth_1_2", []),
        ))

    interactions: dict[str, Any] = {}
    p_list: list[float] = []
    c_names: list[str] = []
    for cname, qh, ql in contrast_specs:
        dh = np.array([diff_by_q[q] for q in qh], dtype=np.float64)
        dl = np.array([diff_by_q[q] for q in ql], dtype=np.float64)
        res = _bootstrap_diff_ci(dh, dl, n_boot=2000, seed=42)
        res["n_high"] = len(qh)
        res["n_low"] = len(ql)
        interactions[cname] = res
        c_names.append(cname)
        p_list.append(res["p_two_sided"])
    qvals = benjamini_hochberg(p_list)
    for cname, qv in zip(c_names, qvals):
        interactions[cname]["bh_fdr_q"] = qv

    # Joint OLS/LPM disentanglement regression (HC1 robust SEs)
    reg_cols = ["calculator_tags", "tagged_binary_ops", "question_percent_marker", "has_div", "question_numeric_fraction", "question_words"]
    if has_dep:
        reg_cols.insert(2, "dep_depth")
    X_rows = []
    y_vec = []
    for q in qids:
        f = features[q]
        row = [1.0] + [float(f[c]) for c in reg_cols]
        X_rows.append(row)
        y_vec.append(diff_by_q[q])
    joint_reg = _ols_hc1(np.array(X_rows, dtype=np.float64), np.array(y_vec, dtype=np.float64), ["intercept"] + reg_cols)

    return {
        "slices": slices_out,
        "interactions_bh_fdr": interactions,
        "joint_lpm_hc1": joint_reg,
    }


def compute_exp_c_fidelity(
    qids: Sequence[str],
    base_recs: Mapping[str, Mapping[str, Any]],
    dense_recs: Mapping[str, Mapping[str, Any]],
    sparse_recs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure per-question behavioral fidelity of a sparse model to its Dense teacher."""
    d_fix_q = [q for q in qids if base_recs[q]["tm"] == 0 and dense_recs[q]["tm"] == 1]
    d_reg_q = [q for q in qids if base_recs[q]["tm"] == 1 and dense_recs[q]["tm"] == 0]
    d_flip_set = set(d_fix_q) | set(d_reg_q)
    s_flip_set = {q for q in qids if sparse_recs[q]["tm"] != base_recs[q]["tm"]}

    fix_ret = sum(int(sparse_recs[q]["tm"] == 1) for q in d_fix_q) / max(len(d_fix_q), 1)
    reg_repro = sum(int(sparse_recs[q]["tm"] == 0) for q in d_reg_q) / max(len(d_reg_q), 1)

    # Exact wrong-answer agreement on questions where Dense CHANGED Base's answer and got it WRONG
    d_wrong_changed = [
        q for q in qids
        if dense_recs[q]["tm"] == 0
        and dense_recs[q]["extracted"] is not None
        and base_recs[q]["extracted"] != dense_recs[q]["extracted"]
    ]
    exact_wrong_agree = sum(
        int(sparse_recs[q]["extracted"] == dense_recs[q]["extracted"])
        for q in d_wrong_changed
    ) / max(len(d_wrong_changed), 1)

    # Exact final-answer agreement & Cohen's kappa on correctness across all N
    n = len(qids)
    exact_all = sum(
        int(sparse_recs[q]["extracted"] is not None and sparse_recs[q]["extracted"] == dense_recs[q]["extracted"])
        for q in qids
    ) / max(n, 1)
    d_vec = np.array([dense_recs[q]["tm"] for q in qids], dtype=np.float64)
    s_vec = np.array([sparse_recs[q]["tm"] for q in qids], dtype=np.float64)
    po = float((d_vec == s_vec).mean())
    pe = float(d_vec.mean() * s_vec.mean() + (1.0 - d_vec.mean()) * (1.0 - s_vec.mean()))
    kappa = (po - pe) / max(1.0 - pe, 1e-12)

    # Flip-set Jaccard & directional flip agreement
    union_flips = d_flip_set | s_flip_set
    inter_flips = d_flip_set & s_flip_set
    flip_jaccard = len(inter_flips) / max(len(union_flips), 1)
    dir_agree = sum(
        int((sparse_recs[q]["tm"] - base_recs[q]["tm"]) == (dense_recs[q]["tm"] - base_recs[q]["tm"]))
        for q in d_flip_set
    ) / max(len(d_flip_set), 1)

    # Response-length delta correlation: corr(len_S - len_B, len_D - len_B)
    dl_d = np.array([dense_recs[q]["tokens"] - base_recs[q]["tokens"] for q in qids], dtype=np.float64)
    dl_s = np.array([sparse_recs[q]["tokens"] - base_recs[q]["tokens"] for q in qids], dtype=np.float64)
    len_corr = float(np.corrcoef(dl_d, dl_s)[0, 1]) if (dl_d.std() > 1e-12 and dl_s.std() > 1e-12) else 0.0

    # Intermediate arithmetic-operation Jaccard similarity vs Dense
    op_jaccards: list[float] = []
    for q in qids:
        od, os_ = dense_recs[q]["ops_set"], sparse_recs[q]["ops_set"]
        if od or os_:
            op_jaccards.append(len(od & os_) / len(od | os_))

    return {
        "n_dense_fixes": len(d_fix_q),
        "n_dense_regs": len(d_reg_q),
        "n_dense_wrong_changed": len(d_wrong_changed),
        "dense_fix_retention": round(fix_ret, 6),
        "dense_regression_repro": round(reg_repro, 6),
        "exact_wrong_answer_agree_on_dense_changed": round(exact_wrong_agree, 6),
        "exact_final_answer_agree_all": round(exact_all, 6),
        "cohen_kappa_vs_dense": round(kappa, 6),
        "flip_set_jaccard": round(flip_jaccard, 6),
        "directional_flip_agree": round(dir_agree, 6),
        "delta_len_pearson_r": round(len_corr, 6),
        "intermediate_op_jaccard_mean": round(float(np.mean(op_jaccards)), 6) if op_jaccards else None,
    }


def compute_phrasing_audit_by_model(
    qids: Sequence[str],
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],
    detected_regimes: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Compute blank-line-invariant ``gold_in_final_sentence`` phrasing telemetry for every model."""
    per_model: dict[str, dict[str, Any]] = {}
    per_item_sent: dict[str, dict[str, bool]] = {}

    for name in sorted(records.keys()):
        recs = records[name]
        if all(recs[q].get("text") is not None and recs[q].get("gold") is not None for q in qids):
            rows = [
                {
                    "id": q,
                    "gold": recs[q]["gold"],
                    "text": recs[q]["text"],
                    "capped": bool(recs[q].get("capped", False)),
                    "true_math_correct": bool(recs[q]["tm"]),
                }
                for q in qids
            ]
            raw = pec.compute_gsm8k_phrasing_audit(rows)
            per_item_sent[name] = raw["per_item_gold_in_final_sentence"]
            entry = {k: v for k, v in raw.items() if k != "per_item_gold_in_final_sentence"}
            entry["available"] = True
            per_model[name] = entry
        else:
            per_model[name] = {"available": False, "reason": "missing text or gold in responses.jsonl"}

    if "base" in per_model and per_model["base"].get("available"):
        base_m = per_model["base"]
        base_pi = per_item_sent["base"]
        for name, m in per_model.items():
            if name == "base" or not m.get("available"):
                continue
            m["delta_tm_pp"] = round(100.0 * (float(m["tm_acc"]) - float(base_m["tm_acc"])), 4)
            m["delta_gold_in_final_sentence_pp"] = round(
                100.0 * (float(m["gold_in_final_sentence_acc"]) - float(base_m["gold_in_final_sentence_acc"])), 4
            )
            m["delta_phrasing_gap_pp"] = round(float(m["phrasing_gap_pp"]) - float(base_m["phrasing_gap_pp"]), 4)
            m["delta_wrong_with_gold_in_final_sentence_count"] = int(
                int(m["wrong_with_gold_in_final_sentence_count"]) - int(base_m["wrong_with_gold_in_final_sentence_count"])
            )
            pi = per_item_sent[name]
            fixes = sum(1 for q in qids if (not base_pi.get(q, False)) and pi.get(q, False))
            regs = sum(1 for q in qids if base_pi.get(q, False) and (not pi.get(q, False)))
            m["sent_vs_base_fixes"] = int(fixes)
            m["sent_vs_base_regs"] = int(regs)
            m["sent_vs_base_mcnemar_two_sided"] = round(float(pec.exact_mcnemar_two_sided(fixes, regs)), 6)

    reset_vs_lnm_by_regime: dict[str, dict[str, Any]] = {}
    metrics = (
        "gold_in_final_sentence_acc",
        "phrasing_gap_pp",
        "wrong_with_gold_in_final_sentence_pct",
        "delta_gold_in_final_sentence_pp",
    )
    for regime, _dense_name in detected_regimes:
        r_names = sorted(n for n in records if n.startswith(f"{regime}_reset_l0_") and per_model.get(n, {}).get("available"))
        lnm_names = sorted(n for n in records if n.startswith(f"{regime}_layer_norm_matched_m") and per_model.get(n, {}).get("available"))
        rank_tests: dict[str, Any] = {}
        if r_names and lnm_names:
            for metric in metrics:
                rv = [float(per_model[n][metric]) for n in r_names if metric in per_model[n] and per_model[n][metric] is not None]
                lv = [float(per_model[n][metric]) for n in lnm_names if metric in per_model[n] and per_model[n][metric] is not None]
                if rv and lv:
                    mw_gt = pdc.exact_mann_whitney_u_pvalue(rv, lv, alternative="greater")
                    mw_2s = pdc.exact_mann_whitney_u_pvalue(rv, lv, alternative="two-sided")
                    rank_tests[metric] = {
                        "reset_l0_mean": round(float(np.mean(rv)), 6),
                        "lnm_mean": round(float(np.mean(lv)), 6),
                        "lnm_std": round(float(np.std(lv, ddof=1)), 6) if len(lv) > 1 else 0.0,
                        "gap": round(float(np.mean(rv) - np.mean(lv)), 6),
                        "exact_p_greater": mw_gt["p_value"],
                        "exact_p_two_sided": mw_2s["p_value"],
                    }
        reset_vs_lnm_by_regime[regime] = rank_tests

    return {
        "per_model": per_model,
        "reset_l0_vs_lnm_by_regime": reset_vs_lnm_by_regime,
    }


def cohort150_resampling_audit(
    qids: Sequence[str],
    cohort150_ids: set[str],
    features: Mapping[str, Mapping[str, Any]],
    base_recs: Mapping[str, Mapping[str, Any]],
    cmp_recs: Mapping[str, Mapping[str, Any]],
    *,
    n_draws: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare actual cohort150 composition vs full test-1319 and resample 10k 150-Q subsets."""
    c_qids = [q for q in qids if q in cohort150_ids]
    if not c_qids:
        return {}
    comp: dict[str, dict[str, float]] = {}
    for col in ("is_long_5plus", "question_percent_marker", "has_div", "question_numeric_fraction", "any_multi_op_tag"):
        comp[col] = {
            "full_1319_pct": round(100.0 * float(np.mean([features[q][col] for q in qids])), 2),
            "cohort150_pct": round(100.0 * float(np.mean([features[q][col] for q in c_qids])), 2),
        }
    diffs = np.array([cmp_recs[q]["tm"] - base_recs[q]["tm"] for q in qids], dtype=np.float64)
    c_mask = np.array([q in cohort150_ids for q in qids], dtype=bool)
    obs_c150_gap = float(diffs[c_mask].mean())
    full_gap = float(diffs.mean())

    rng = np.random.default_rng(seed)
    n = len(qids)
    k = len(c_qids)
    sim_gaps = np.empty(n_draws, dtype=np.float64)
    for i in range(n_draws):
        idx = rng.choice(n, size=k, replace=False)
        sim_gaps[i] = diffs[idx].mean()
    p_ge_obs = float((sim_gaps >= obs_c150_gap - 1e-12).mean())
    p_ge_4pp = float((sim_gaps >= 0.04 - 1e-12).mean())
    return {
        "n_cohort": k,
        "composition": comp,
        "full_1319_gap_pp": round(100.0 * full_gap, 3),
        "observed_cohort150_gap_pp": round(100.0 * obs_c150_gap, 3),
        "prob_random_150_ge_obs": round(p_ge_obs, 5),
        "prob_random_150_ge_4pp": round(p_ge_4pp, 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-GPU CPU behavioral analysis of test-1319 (Astra Exp A, B, C)")
    ap.add_argument("--test1319-dir", required=True, help="Directory containing base/, dense_k2/, etc.")
    ap.add_argument("--features-csv", default=None, help="Optional precomputed gsm8k_test_1319_features.csv")
    ap.add_argument("--gsm8k-parquet", default=None, help="Local GSM8K test parquet for full question text, DAG dep_depth & linguistic features")
    ap.add_argument("--allow-no-question-text", action="store_true", help="Explicitly allow running without --gsm8k-parquet or --features-csv (question features will be empty)")
    ap.add_argument("--cohort150-items", default=None, help="Optional cohort150 JSON for composition & resampling audit")
    ap.add_argument("--out-json", default=None, help="Output JSON path (default: <test1319-dir>/behavioral_analysis.json)")
    args = ap.parse_args()

    tdir = Path(args.test1319_dir)
    out_json = Path(args.out_json) if args.out_json else (tdir / "behavioral_analysis.json")

    # Discover all evaluated models
    model_dirs = {p.name: p for p in sorted(tdir.iterdir()) if p.is_dir() and (p / "summary.json").is_file()}
    if "base" not in model_dirs:
        raise FileNotFoundError(f"Missing base/summary.json under {tdir}")

    raw_records = {name: load_model_records(p) for name, p in model_dirs.items()}
    qids = sorted(raw_records["base"].keys(), key=lambda s: int(s.split(":")[-1]))
    expected_n = len(qids)
    qids_set = set(qids)
    records: dict[str, dict[str, dict[str, Any]]] = {}
    dropped_models: dict[str, str] = {}
    for k, v in raw_records.items():
        if len(v) == expected_n and set(v.keys()) == qids_set:
            records[k] = v
        else:
            dropped_models[k] = f"n={len(v)} (expected {expected_n}) or mismatched question IDs"
    if dropped_models:
        print(f"[WARN] Dropped {len(dropped_models)} incomplete/mismatched model(s) from analysis: {dropped_models}")

    # Build features: fail loudly on missing/mistyped parquet or CSV unless --allow-no-question-text is explicit
    if args.gsm8k_parquet and not Path(args.gsm8k_parquet).is_file():
        raise FileNotFoundError(f"--gsm8k-parquet not found: {args.gsm8k_parquet}")
    if args.features_csv and not Path(args.features_csv).is_file():
        raise FileNotFoundError(f"--features-csv not found: {args.features_csv}")

    features: dict[str, dict[str, Any]] = {}
    if args.gsm8k_parquet:
        import pyarrow.parquet as pq

        tbl = pq.read_table(args.gsm8k_parquet)
        for idx, (q_txt, a_txt) in enumerate(zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist())):
            qid = f"gsm8k:test:{idx}"
            if qid in records["base"]:
                features[qid] = extract_question_features(idx, q_txt, a_txt)
    elif args.features_csv:
        features = load_features_from_csv(args.features_csv)
        # Augment with DAG dep_depth straight from base/responses.jsonl gold strings if present!
        for q in qids:
            g = records["base"][q].get("gold")
            if isinstance(g, str) and q in features:
                dd = compute_dag_dependency_depth(g)
                features[q]["dep_depth"] = dd
                features[q]["depth_group"] = "depth_0" if dd == 0 else ("depth_1_2" if dd <= 2 else ("depth_3_4" if dd <= 4 else "depth_5_plus"))
    elif args.allow_no_question_text:
        print("[WARN] Running without --gsm8k-parquet or --features-csv (--allow-no-question-text): question-text features (%, $, fractions, words) will be 0!")
        for q in qids:
            idx = int(q.split(":")[-1])
            g = str(records["base"][q].get("gold") or "")
            features[q] = extract_question_features(idx, "", g)
    else:
        raise ValueError(
            "Experiment B requires question text: pass --gsm8k-parquet <path> or --features-csv <path> "
            "(or pass --allow-no-question-text to run explicitly without question-text features)."
        )

    # Experiment A: Transitions vs base for every model
    exp_a = {
        name: compute_exp_a_transitions(qids, records["base"], recs)
        for name, recs in records.items() if name != "base"
    }

    # Experiment B: Subgroup & 4-axis complexity analysis for EVERY evaluated model (Dense, Reset-L0, Random controls, GRPO)
    exp_b_targets = [n for n in sorted(records.keys()) if n != "base"]
    exp_b = {
        name: compute_exp_b_subgroups(qids, features, records["base"], records[name])
        for name in exp_b_targets
    }

    # Experiment C: Learned (Reset-L0) vs Random (LNM / LM) behavioral fidelity to Dense (+ GRPO single-pair)
    exp_c: dict[str, Any] = {}
    detected_regimes = [
        (name[len("dense_"):], name)
        for name in sorted(records)
        if name.startswith("dense_") and name != "dense_offgrpo"
    ]
    for regime, dense_name in detected_regimes:
        r_names = sorted(n for n in records if n.startswith(f"{regime}_reset_l0_"))
        lnm_names = sorted(n for n in records if n.startswith(f"{regime}_layer_norm_matched_m"))
        lm_names = sorted(n for n in records if n.startswith(f"{regime}_layer_matched_m"))
        per_m = {
            n: compute_exp_c_fidelity(qids, records["base"], records[dense_name], records[n])
            for n in (r_names + lnm_names + lm_names)
        }
        rank_tests: dict[str, Any] = {}
        if r_names and lnm_names:
            for metric in (
                "dense_fix_retention",
                "dense_regression_repro",
                "exact_wrong_answer_agree_on_dense_changed",
                "exact_final_answer_agree_all",
                "cohen_kappa_vs_dense",
                "flip_set_jaccard",
                "directional_flip_agree",
                "delta_len_pearson_r",
                "intermediate_op_jaccard_mean",
            ):
                rv = [per_m[n][metric] for n in r_names if per_m[n].get(metric) is not None]
                lv = [per_m[n][metric] for n in lnm_names if per_m[n].get(metric) is not None]
                if rv and lv:
                    mw_gt = pdc.exact_mann_whitney_u_pvalue(rv, lv, alternative="greater")
                    mw_2s = pdc.exact_mann_whitney_u_pvalue(rv, lv, alternative="two-sided")
                    rank_tests[metric] = {
                        "reset_l0_mean": round(float(np.mean(rv)), 6),
                        "lnm_mean": round(float(np.mean(lv)), 6),
                        "lnm_std": round(float(np.std(lv, ddof=1)), 6) if len(lv) > 1 else 0.0,
                        "gap": round(float(np.mean(rv) - np.mean(lv)), 6),
                        "exact_p_greater": mw_gt["p_value"],
                        "exact_p_two_sided": mw_2s["p_value"],
                    }
        exp_c[regime] = {"per_model": per_m, "reset_l0_vs_lnm_rank_tests": rank_tests}

    if "dense_offgrpo" in records and "offgrpo_distill_r2_4n" in records:
        exp_c["offgrpo"] = {
            "per_model": {
                "offgrpo_distill_r2_4n": compute_exp_c_fidelity(
                    qids, records["base"], records["dense_offgrpo"], records["offgrpo_distill_r2_4n"]
                )
            },
            "note": "Single sparse distilled model vs dense_offgrpo (no GRPO random controls in manifest).",
        }

    # Optional cohort150 composition + resampling audit
    c150_audit: dict[str, Any] = {}
    if args.cohort150_items and Path(args.cohort150_items).is_file():
        c150_rows = pdc.load_items_or_sequences(args.cohort150_items)
        c150_ids = {f"gsm8k:test:{int(r['source_index'])}" for r in c150_rows}
        for name in ("dense_k2", "k2_reset_l0_s42", "k2_reset_l0_s43", "dense_gold"):
            if name in records:
                c150_audit[name] = cohort150_resampling_audit(
                    qids, c150_ids, features, records["base"], records[name]
                )

    phrasing_audit = compute_phrasing_audit_by_model(qids, records, detected_regimes)

    result = {
        "n_questions": expected_n,
        "models_analyzed": sorted(records.keys()),
        "dropped_models": dropped_models,
        "exp_a_transitions": exp_a,
        "exp_b_subgroups": exp_b,
        "exp_c_fidelity": exp_c,
        "phrasing_audit": phrasing_audit,
        "cohort150_audit": c150_audit,
    }
    pdc.write_json_atomic(out_json, result)
    print(f"Wrote {out_json} ({len(records)} models, n={expected_n})")
    print("\n=== EXPERIMENT A: TRANSITIONS VS BASE ===")
    for name, st in exp_a.items():
        print(
            f"  {name:28s} | TM={100*st['model_tm_acc']:6.2f}% (net={st['net_pp']:+6.2f} pp) "
            f"| F={st['fixes']:3d} R={st['regressions']:3d} | flip={st['flip_rate_pct']:5.2f}% | W->diffW={st['wrong_to_different_wrong']:3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
