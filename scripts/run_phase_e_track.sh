#!/usr/bin/env bash
# Phase E Track Driver (Llama-3.1-8B-Instruct Full-GSM8K: Gold + Gated k=2)
# Follows docs/agents/experiment-lessons.md:
#   - NO_STOP=1 by default (NEVER auto-stops Pod!).
#   - Keeps HF_HOME, PIP_CACHE_DIR, models, lenses, and work dir on local NVMe (/root/).
#   - Mirrors all completed units to /workspace via shutil.copyfile and backs up to HF.
set -uo pipefail

TRACK=""
UPLOAD_HF=""
SKIP_MATH500=""
SKIP_PARITY=""
MAX_PROJ_HRS=""
OVERRIDE_HR_GATE=""
CAUSAL_REGIME=""
CAUSAL_STAGES="b1,b2"
PLAN_MODE="preset"
CONTROL_SEEDS=""
ONLY_ARM=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --track) TRACK="$2"; shift 2 ;;
    --upload-hf) UPLOAD_HF="--upload-hf"; shift ;;
    --skip-math500) SKIP_MATH500="--skip-math500"; shift ;;
    --skip-parity) SKIP_PARITY="1"; shift ;;
    --override-hard-rft-gate) OVERRIDE_HR_GATE="--override-k2-gate"; shift ;;
    --max-projected-hours) MAX_PROJ_HRS="--max-projected-hours $2"; shift 2 ;;
    --regime) CAUSAL_REGIME="$2"; shift 2 ;;
    --causal-stages) CAUSAL_STAGES="$2"; shift 2 ;;
    --plan-mode) PLAN_MODE="$2"; shift 2 ;;
    --control-seeds) CONTROL_SEEDS="$2"; shift 2 ;;
    --only-arm) ONLY_ARM="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

parse_control_seeds() {
  local raw="${1//,/ }"
  read -r -a CTRL_SEED_ARGS <<< "$raw"
}

if [[ -z "$TRACK" ]]; then
  echo "Usage: bash scripts/run_phase_e_track.sh --track <prep|scout|hard_rft_scout|wave1_diag|wave2_s42_probe|wave2_hard_rft_sparse|wave2_k2_sparse|wave2_sparse|wave3_causal|wave4_gold_controls|wave4_hard_rft_controls|wave4_k2_controls|p0_b3|p0_geom|p0_budget_repeats|p0_fresh_gold|p0_fresh_onpolicy|gold|k2_gate|k2_full> [--regime <reg>] [--causal-stages b1,b2] [--plan-mode preset|loo|preset+loo] [--control-seeds \"42 43 44\"] [--only-arm all|arm_b|arm_c] [--upload-hf] [--skip-math500] [--override-hard-rft-gate]" >&2
  exit 2
fi

export HF_HOME="/root/.hf_cache"
export PIP_CACHE_DIR="/root/.pip_cache"
export HF_HUB_ENABLE_HF_TRANSFER="0"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="/workspace/neuron-audit/c-attribution/phase-e"
mkdir -p "$LOG_DIR" "/root/.hf_cache" "/root/models" "/root/lenses" "/root/phase-e-work"
LOG_FILE="${LOG_DIR}/phase_e_${TRACK}.log"

run_step() {
  local label="$1"
  shift
  echo "================================================================" | tee -a "$LOG_FILE"
  echo "[Phase E] START ${label} at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG_FILE"
  echo "================================================================" | tee -a "$LOG_FILE"
  "$@" 2>&1 | tee -a "$LOG_FILE"
  local rc="${PIPESTATUS[0]}"
  echo "[Phase E] END ${label} (exit=${rc}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG_FILE"
  return "$rc"
}

cd "$REPO_ROOT"

case "$TRACK" in
  prep)
    run_step "Stage 1: Data Prep + k=2 Rollouts" \
      python3 -u scripts/run_phase_e_prepare_data.py $UPLOAD_HF || exit $?
    ;;

  scout)
    run_step "Scout 1/5: Data Prep + Single-BOS k=2 Rollouts" \
      python3 -u scripts/run_phase_e_prepare_data.py --skip-lens-download $UPLOAD_HF || exit $?
    run_step "Scout 2/5: Dense Gold LoRA (2 ep, 7,000 train)" \
      python3 -u scripts/run_phase_e_train_dense.py --regime gold $UPLOAD_HF || exit $?
    run_step "Scout 3/5: Dense k=2 LoRA (2 ep, ~6,230 train)" \
      python3 -u scripts/run_phase_e_train_dense.py --regime k2 $UPLOAD_HF || exit $?
    run_step "Scout 4/5: Single-BOS vLLM Eval (Base + Dense Gold + Dense k=2 on test-1319 & MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode scout $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Scout 5/5: CPU Exp A & Exp B Subgroup Breakdown (Dense Gold & Dense k=2 vs Base)" \
      python3 -u scripts/run_phase_e_analyze.py --regime scout --only behavior $UPLOAD_HF || exit $?
    ;;

  hard_rft_scout)
    run_step "Hard-RFT 1/4: G=8 Frontier Rollouts (drop 8/8 & 0/8, keep 1..7/8)" \
      python3 -u scripts/run_phase_e_prepare_hard_rft.py $UPLOAD_HF || exit $?
    run_step "Hard-RFT 2/4: Dense Hard-RFT LoRA (r=1, 3 ep on ~2,400 frontier items)" \
      python3 -u scripts/run_phase_e_train_dense.py --regime hard_rft --data-dir /root/phase-e-work/hard_rft/data --epochs 3.0 $UPLOAD_HF || exit $?
    run_step "Hard-RFT 3/4: Single-BOS vLLM Gate Eval (Base vs Dense Hard-RFT on test-1319 & MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode hard_rft_gate $SKIP_MATH500 $UPLOAD_HF
    rc=$?
    run_step "Hard-RFT 4/4: CPU Exp A & Exp B Subgroup Breakdown (Dense Hard-RFT vs Base)" \
      python3 -u scripts/run_phase_e_analyze.py --regime hard_rft --only behavior $UPLOAD_HF || exit $?
    exit "$rc"
    ;;

  gold)
    run_step "Stage 1: Ensure Data Prep (Gold + k=2)" \
      python3 -u scripts/run_phase_e_prepare_data.py $UPLOAD_HF || exit $?
    run_step "Stage 2A: Dense Gold LoRA" \
      python3 -u scripts/run_phase_e_train_dense.py --regime gold $UPLOAD_HF || exit $?
    run_step "Stage 2B: Sparse L0 Gold (s42 & s43)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime gold $UPLOAD_HF || exit $?
    if [[ -z "$SKIP_PARITY" ]]; then
      run_step "Stage 2B-Gate: 150-Q PyTorch vs vLLM BF16 Parity Gate" \
        python3 -u scripts/run_phase_e_vllm_eval.py --mode parity_gate || exit $?
    fi
    run_step "Stage 2C: Gold Controls (2 Reset-L0 + 8 Random LNM)" \
      python3 -u scripts/run_phase_e_train_controls.py --regime gold $MAX_PROJ_HRS $UPLOAD_HF || exit $?
    run_step "Stage 2D-Eval: Full Gold test-1319 + MATH-500 vLLM Eval" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode gold $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Stage 2D-Analyze: Gold val473 CE Decomp + Exp A/B/C + J/R-Lenses" \
      python3 -u scripts/run_phase_e_analyze.py --regime gold $UPLOAD_HF || exit $?
    ;;

  k2_gate)
    run_step "Stage 1: Ensure Data Prep (Gold + k=2)" \
      python3 -u scripts/run_phase_e_prepare_data.py $UPLOAD_HF || exit $?
    run_step "Stage 3A: Dense k=2 LoRA" \
      python3 -u scripts/run_phase_e_train_dense.py --regime k2 $UPLOAD_HF || exit $?
    run_step "Stage 3A-Gate: Dense k=2 vs Base Go/No-Go Gate (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode k2_gate $SKIP_MATH500 $UPLOAD_HF
    rc=$?
    run_step "Stage 3A-Behavior: Dense k=2 Exp A/B/C vs Base" \
      python3 -u scripts/run_phase_e_analyze.py --regime k2 --only behavior $UPLOAD_HF || exit $?
    exit "$rc"
    ;;

  k2_full)
    run_step "Stage 3B: Sparse L0 k=2 (s42 & s43)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime k2 $UPLOAD_HF || exit $?
    run_step "Stage 3C: k=2 Controls (2 Reset-L0 + 8 Random LNM)" \
      python3 -u scripts/run_phase_e_train_controls.py --regime k2 $MAX_PROJ_HRS $UPLOAD_HF || exit $?
    run_step "Stage 3D-Eval: Full k=2 test-1319 + MATH-500 vLLM Eval" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode k2_full $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Stage 3D-Analyze: k=2 val473 CE Decomp + Exp A/B/C + J/R-Lenses" \
      python3 -u scripts/run_phase_e_analyze.py --regime k2 $UPLOAD_HF || exit $?
    ;;

  wave1_diag)
    run_step "Wave 1 (1/3): Gold val473 CE Decomp (10 roles) + Dense Forward-KL + J/R-Lenses (auto-restores from mirror)" \
      python3 -u scripts/run_phase_e_analyze.py --regime gold --only ce_decomp,dense_kl,lenses $UPLOAD_HF || exit $?
    run_step "Wave 1 (2/3): k=2 Dense-only CE Decomp (PR_token, deciles, cancellation, 10 roles)" \
      python3 -u scripts/run_phase_e_analyze.py --regime k2 --only ce_decomp $UPLOAD_HF || exit $?
    run_step "Wave 1 (3/3): Hard-RFT Dense-only CE Decomp (PR_token, deciles, post-answer prose & trailing numbers)" \
      python3 -u scripts/run_phase_e_analyze.py --regime hard_rft --only ce_decomp $UPLOAD_HF || exit $?
    ;;

  wave2_s42_probe)
    run_step "Wave 2 Probe (1/2): Hard-RFT Sparse L0 s42 ONLY (Gold discovery LR + 0.10 post-freeze consolidation floor; health-gated)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime hard_rft --seeds 42 $OVERRIDE_HR_GATE --consolidation-lr-ratio 0.10 $UPLOAD_HF || exit $?
    run_step "Wave 2 Probe (2/2): k=2 Sparse L0 s42 ONLY (Gold discovery LR + 0.10 post-freeze consolidation floor; health-gated)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime k2 --seeds 42 --override-k2-gate --consolidation-lr-ratio 0.10 $UPLOAD_HF || exit $?
    ;;

  wave2_hard_rft_sparse)
    run_step "Wave 2A (1/3): Hard-RFT Sparse L0 (s42 health-gated -> s43; Gold discovery LR + 0.10 consolidation floor)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime hard_rft $OVERRIDE_HR_GATE --consolidation-lr-ratio 0.10 $UPLOAD_HF || exit $?
    run_step "Wave 2A (2/3): Hard-RFT Sparse vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode hard_rft_sparse $OVERRIDE_HR_GATE $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 2A (3/3): Hard-RFT Full Analysis (CE decomp + Dense KL + Exp A/B/C + J/R-Lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime hard_rft --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    ;;

  wave2_k2_sparse)
    run_step "Wave 2B (1/3): k=2 Sparse L0 (s42 health-gated -> s43; Gold discovery LR + 0.10 consolidation floor)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime k2 --override-k2-gate --consolidation-lr-ratio 0.10 $UPLOAD_HF || exit $?
    run_step "Wave 2B (2/3): k=2 Sparse vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode k2_sparse --override-k2-gate $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 2B (3/3): k=2 Full Analysis (CE decomp + Dense KL + Exp A/B/C + J/R-Lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime k2 --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    ;;

  wave2_sparse)
    run_step "Wave 2A (1/6): Hard-RFT Sparse L0 (s42 health-gated -> s43; Gold discovery LR + 0.10 consolidation floor)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime hard_rft $OVERRIDE_HR_GATE --consolidation-lr-ratio 0.10 $UPLOAD_HF || exit $?
    run_step "Wave 2A (2/6): Hard-RFT Sparse vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode hard_rft_sparse $OVERRIDE_HR_GATE $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 2A (3/6): Hard-RFT Full Analysis (CE decomp + Dense KL + Exp A/B/C + J/R-Lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime hard_rft --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    run_step "Wave 2B (4/6): k=2 Sparse L0 (s42 health-gated -> s43; Gold discovery LR + 0.10 consolidation floor)" \
      python3 -u scripts/run_phase_e_train_sparse.py --regime k2 --override-k2-gate --consolidation-lr-ratio 0.10 $UPLOAD_HF || exit $?
    run_step "Wave 2B (5/6): k=2 Sparse vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode k2_sparse --override-k2-gate $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 2B (6/6): k=2 Full Analysis (CE decomp + Dense KL + Exp A/B/C + J/R-Lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime k2 --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    ;;

  wave3_causal)
    if [[ -n "$CAUSAL_REGIME" ]]; then
      REGIME_LIST=("$CAUSAL_REGIME")
    else
      REGIME_LIST=("gold" "hard_rft" "k2")
    fi
    for reg in "${REGIME_LIST[@]}"; do
      GATE_FLAG=""
      if [[ "$reg" == "k2" ]]; then
        GATE_FLAG="--override-k2-gate"
      elif [[ "$reg" == "hard_rft" ]]; then
        GATE_FLAG="$OVERRIDE_HR_GATE"
      fi
      run_step "Wave 3 (${reg}): B1 Activation Shifts + B2 Surgical Causal Ablations (stages=${CAUSAL_STAGES}, plan=${PLAN_MODE})" \
        python3 -u scripts/run_phase_e_causal_ablation.py --regime "$reg" --stages "$CAUSAL_STAGES" --plan-mode "$PLAN_MODE" $GATE_FLAG $SKIP_MATH500 $UPLOAD_HF || exit $?
    done
    ;;

  wave4_gold_controls)
    parse_control_seeds "${CONTROL_SEEDS:-42 43}"
    ARM_ARGS=()
    if [[ -n "$ONLY_ARM" ]]; then
      ARM_ARGS=(--only-arm "$ONLY_ARM")
    fi
    EVAL_CTRL_ARGS=()
    if [[ -z "$ONLY_ARM" || "$ONLY_ARM" == "all" ]]; then
      EVAL_CTRL_ARGS=(--control-seeds "${CTRL_SEED_ARGS[@]}")
    fi
    run_step "Wave 4 Gold (1/3): Matched Controls (seeds=${CTRL_SEED_ARGS[*]}, arm=${ONLY_ARM:-all})" \
      python3 -u scripts/run_phase_e_train_controls.py --regime gold --seeds "${CTRL_SEED_ARGS[@]}" "${ARM_ARGS[@]}" $MAX_PROJ_HRS $UPLOAD_HF || exit $?
    run_step "Wave 4 Gold (2/3): Full Single-BOS vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode gold "${EVAL_CTRL_ARGS[@]}" $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 4 Gold (3/3): Full Analysis (ce_decomp + dense_kl + behavior + lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime gold --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    ;;

  wave4_hard_rft_controls)
    parse_control_seeds "${CONTROL_SEEDS:-42 43 44}"
    ARM_ARGS=()
    if [[ -n "$ONLY_ARM" ]]; then
      ARM_ARGS=(--only-arm "$ONLY_ARM")
    fi
    EVAL_CTRL_ARGS=()
    if [[ -z "$ONLY_ARM" || "$ONLY_ARM" == "all" ]]; then
      EVAL_CTRL_ARGS=(--control-seeds "${CTRL_SEED_ARGS[@]}")
    fi
    run_step "Wave 4 Hard-RFT (1/4): Matched Controls (seeds=${CTRL_SEED_ARGS[*]}, arm=${ONLY_ARM:-all})" \
      python3 -u scripts/run_phase_e_train_controls.py --regime hard_rft --seeds "${CTRL_SEED_ARGS[@]}" "${ARM_ARGS[@]}" $OVERRIDE_HR_GATE $MAX_PROJ_HRS $UPLOAD_HF || exit $?
    run_step "Wave 4 Hard-RFT (2/4): Full Single-BOS vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode hard_rft_full "${EVAL_CTRL_ARGS[@]}" $OVERRIDE_HR_GATE $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 4 Hard-RFT (3/4): Full Analysis (ce_decomp + dense_kl + behavior + lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime hard_rft --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    run_step "Wave 4 Hard-RFT (4/4): T1 Geometry Audit (sparse + Reset-L0 + Random LNM)" \
      python3 -u scripts/run_phase_e_t1_geometry_audit.py --regimes hard_rft --seeds "${CTRL_SEED_ARGS[@]}" --include-controls --include-reset-controls --output-tag hard_rft_controls $UPLOAD_HF || exit $?
    ;;

  wave4_k2_controls)
    parse_control_seeds "${CONTROL_SEEDS:-42 43 44}"
    ARM_ARGS=()
    if [[ -n "$ONLY_ARM" ]]; then
      ARM_ARGS=(--only-arm "$ONLY_ARM")
    fi
    EVAL_CTRL_ARGS=()
    if [[ -z "$ONLY_ARM" || "$ONLY_ARM" == "all" ]]; then
      EVAL_CTRL_ARGS=(--control-seeds "${CTRL_SEED_ARGS[@]}")
    fi
    run_step "Wave 4 k=2 (1/4): Matched Controls (seeds=${CTRL_SEED_ARGS[*]}, arm=${ONLY_ARM:-all})" \
      python3 -u scripts/run_phase_e_train_controls.py --regime k2 --seeds "${CTRL_SEED_ARGS[@]}" "${ARM_ARGS[@]}" --override-k2-gate $MAX_PROJ_HRS $UPLOAD_HF || exit $?
    run_step "Wave 4 k=2 (2/4): Full Single-BOS vLLM Eval (test-1319 + MATH-500)" \
      python3 -u scripts/run_phase_e_vllm_eval.py --mode k2_full "${EVAL_CTRL_ARGS[@]}" --override-k2-gate $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "Wave 4 k=2 (3/4): Full Analysis (ce_decomp + dense_kl + behavior + lenses)" \
      python3 -u scripts/run_phase_e_analyze.py --regime k2 --only ce_decomp,dense_kl,behavior,lenses $UPLOAD_HF || exit $?
    run_step "Wave 4 k=2 (4/4): T1 Geometry Audit (sparse + Reset-L0 + Random LNM)" \
      python3 -u scripts/run_phase_e_t1_geometry_audit.py --regimes k2 --seeds "${CTRL_SEED_ARGS[@]}" --include-controls --include-reset-controls --output-tag k2_controls $UPLOAD_HF || exit $?
    ;;

  p0_b3)
    run_step "P0-1: B3 Per-Edit & Group Role/Decile CE Attribution (Gold/k2/Hard-RFT s42+s43 + Gold m5,m6,m7 + .npz traces)" \
      python3 -u scripts/run_phase_e_b3_loss_attribution.py \
      --regimes gold,k2,hard_rft --seeds 42 43 \
      --include-random-controls m5,m6,m7 \
      $UPLOAD_HF || exit $?
    ;;

  p0_geom)
    run_step "P0-2: T1 Static/Unit-Norm/Residual/Read-Cos + Active Write W(t) PR Geometry Audit" \
      python3 -u scripts/run_phase_e_t1_geometry_audit.py \
      --regimes gold,k2,hard_rft --seeds 42 43 \
      --include-gold-random \
      $UPLOAD_HF || exit $?
    ;;

  p0_budget_repeats)
    KEY_GROUPS="ablate_l6_newlines,loo_l6_3810,loo_l6_9093,loo_l15_7111,ablate_l20_2269,ablate_all_4_ood_suspects,ablate_other_3_non_suspects,loo_l6_11581,ablate_l27_9267,loo_l14_11141"
    run_step "P0-3 (1/2): Gold s42+s43 Longer Budget (2048 GSM8K / 3072 MATH-500)" \
      python3 -u scripts/run_phase_e_causal_ablation.py \
      --regime gold --seeds 42 43 --stages b2 --plan-mode preset+loo \
      --only-groups "$KEY_GROUPS" \
      --gsm8k-max-tokens 2048 --math500-max-tokens 3072 \
      --output-tag budget2048_3072 $SKIP_MATH500 $UPLOAD_HF || exit $?
    REP_GROUPS="ablate_l6_newlines,loo_l15_7111,ablate_l20_2269,loo_l6_11581,ablate_l27_9267"
    run_step "P0-3 (2/2): Gold s42+s43 3x Decoding Repeats (Empirical BF16 Jitter Floor)" \
      python3 -u scripts/run_phase_e_causal_ablation.py \
      --regime gold --seeds 42 43 --stages b2 --plan-mode preset+loo \
      --only-groups "$REP_GROUPS" --n-repeats 3 \
      --output-tag repeats3x $SKIP_MATH500 $UPLOAD_HF || exit $?
    ;;

  p0_fresh_gold)
    run_step "P0-4 (1/3): Fresh Gold Sparse Seeds (s44, s45, s46 at pinned lambda=0.0028154653911086095)" \
      python3 -u scripts/run_phase_e_train_sparse.py \
      --regime gold --seeds 44 45 46 \
      --lambda-override 0.0028154653911086095 --no-calibrate-s42 \
      $UPLOAD_HF || exit $?
    run_step "P0-4 (2/3): Fresh Gold B1 + B2 LOO (s44, s45, s46)" \
      python3 -u scripts/run_phase_e_causal_ablation.py \
      --regime gold --seeds 44 45 46 --stages b1,b2 --plan-mode loo \
      --output-tag seeds44_46 $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "P0-4 (3/3): Fresh Gold B3 Role/Decile CE Attribution (s44, s45, s46)" \
      python3 -u scripts/run_phase_e_b3_loss_attribution.py \
      --regimes gold --seeds 44 45 46 --output-tag gold_s44_46 \
      $UPLOAD_HF || exit $?
    ;;

  p0_fresh_onpolicy)
    run_step "P0-5 (1/4): Fresh k=2 Sparse Seed s44 (pinned lambda=2.643612830613393e-05)" \
      python3 -u scripts/run_phase_e_train_sparse.py \
      --regime k2 --seeds 44 \
      --lambda-override 2.643612830613393e-05 --no-calibrate-s42 \
      --consolidation-lr-ratio 0.10 --override-k2-gate $UPLOAD_HF || exit $?
    run_step "P0-5 (2/4): Fresh Hard-RFT Sparse Seed s44 (pinned lambda=3.3136747326955544e-05)" \
      python3 -u scripts/run_phase_e_train_sparse.py \
      --regime hard_rft --seeds 44 \
      --lambda-override 3.3136747326955544e-05 --no-calibrate-s42 \
      --consolidation-lr-ratio 0.10 $OVERRIDE_HR_GATE $UPLOAD_HF || exit $?
    run_step "P0-5 (3/4): Fresh On-Policy B1 Activation Shifts (k2 s44)" \
      python3 -u scripts/run_phase_e_causal_ablation.py --regime k2 --seeds 44 --stages b1 --output-tag seed44 --override-k2-gate $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "P0-5 (3b/4): Fresh On-Policy B1 Activation Shifts (hard_rft s44)" \
      python3 -u scripts/run_phase_e_causal_ablation.py --regime hard_rft --seeds 44 --stages b1 --output-tag seed44 $OVERRIDE_HR_GATE $SKIP_MATH500 $UPLOAD_HF || exit $?
    run_step "P0-5 (4/4): Fresh On-Policy B3 Role/Decile CE Attribution (k2 & hard_rft s44)" \
      python3 -u scripts/run_phase_e_b3_loss_attribution.py \
      --regimes k2,hard_rft --seeds 44 --output-tag onpolicy_s44 \
      $UPLOAD_HF || exit $?
    ;;

  *)
    echo "Invalid --track '$TRACK' (expected prep|scout|hard_rft_scout|wave1_diag|wave2_s42_probe|wave2_hard_rft_sparse|wave2_k2_sparse|wave2_sparse|wave3_causal|wave4_gold_controls|wave4_hard_rft_controls|wave4_k2_controls|p0_b3|p0_geom|p0_budget_repeats|p0_fresh_gold|p0_fresh_onpolicy|gold|k2_gate|k2_full)" >&2
    exit 2
    ;;
esac

echo "[Phase E] Track '${TRACK}' finished cleanly. Pod remains running (NO_STOP=1)." | tee -a "$LOG_FILE"
