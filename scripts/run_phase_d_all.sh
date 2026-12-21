#!/usr/bin/env bash
set -euo pipefail

# Unattended RunPod runner for Phase D (Stages 1, 2a/2b, 2c, and 3).
# - Runs CPU pytest preflight first.
# - Auto-detects Gold's saved order.json for exact sp.full_order parity.
# - No hour cap by default (--max-projected-hours 0).
# - Always writes runner_status.json, attempts best-effort HF backup (if HF_TOKEN is set),
#   and stops the Pod via runpodctl on BOTH completion and failure (unless --no-stop).

MODE="all"
MAX_HOURS="0"
ARTIFACTS_ROOT="/workspace/neuron-audit/c-attribution"
MODEL_DIR="/workspace/neuron-audit/inputs/models/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
OUT_ROOT=""
HF_REPO="Prasadmahadik/spar-sparse-rewiring-artifacts"
NO_STOP="0"
SKIP_LR_PROBE="0"
M_LAYER="5"
M_NORM="8"
EXTRA_STAGE3_ARGS=()

usage() {
  cat <<'EOF'
Usage: bash scripts/run_phase_d_all.sh [options]
  --mode all|wave1|stage3-rest   Execution mode (default: all)
  --max-projected-hours <float>  Optional timing gate cap; 0 = no cap (default: 0)
  --artifacts-root <path>        c-attribution root on volume
  --model-dir <path>             Pinned Qwen2.5-1.5B-Instruct snapshot dir
  --out-root <path>              Output directory (default: <artifacts-root>/phase-d)
  --hf-repo <owner/repo>         Private HF backup repo (used if HF_TOKEN is set)
  --m-layer <int>                Stage 3 layer_matched draws (default: 5)
  --m-norm <int>                 Stage 3 layer_norm_matched draws (default: 8)
  --skip-lr-probe                Skip Option 2A 448/64 LR sensitivity probe
  --no-stop                      Do NOT stop the RunPod Pod when finished
  -h, --help                     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --max-projected-hours) MAX_HOURS="$2"; shift 2 ;;
    --artifacts-root) ARTIFACTS_ROOT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --hf-repo) HF_REPO="$2"; shift 2 ;;
    --m-layer) M_LAYER="$2"; shift 2 ;;
    --m-norm) M_NORM="$2"; shift 2 ;;
    --skip-lr-probe) SKIP_LR_PROBE="1"; shift ;;
    --no-stop) NO_STOP="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

case "$MODE" in
  all|wave1|stage3-rest) ;;
  *) echo "[ERROR] Invalid --mode '$MODE' (expected: all|wave1|stage3-rest)" >&2; exit 1 ;;
esac

if [[ -z "$OUT_ROOT" ]]; then
  OUT_ROOT="${ARTIFACTS_ROOT%/}/phase-d"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$OUT_ROOT"

STARTED_UTC="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
START_EPOCH="$(date +%s)"
PYTHON_BIN="$(command -v python || command -v python3)"
PYTEST_BIN="$(command -v pytest || true)"

cleanup() {
  local rc=$?
  local finished_utc elapsed
  finished_utc="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  elapsed="$(( $(date +%s) - START_EPOCH ))"

  echo ""
  echo "================================================================"
  if [[ "$rc" -eq 0 ]]; then
    echo "[Phase D] FINISHED OK at ${finished_utc} (elapsed ${elapsed}s, mode=${MODE})"
  else
    echo "[Phase D] FAILED (exit=${rc}) at ${finished_utc} (elapsed ${elapsed}s, mode=${MODE})"
  fi
  echo "================================================================"

  # Write runner status manifest
  "$PYTHON_BIN" - "$OUT_ROOT/runner_status.json" "$rc" "$MODE" "$STARTED_UTC" "$finished_utc" "$elapsed" "${RUNPOD_POD_ID:-}" <<'PY' || true
import json, sys
from pathlib import Path
out, rc, mode, s_utc, f_utc, elap, pod_id = sys.argv[1:8]
Path(out).write_text(json.dumps({
    "exit_code": int(rc),
    "mode": mode,
    "started_utc": s_utc,
    "finished_utc": f_utc,
    "elapsed_sec": int(elap),
    "pod_id": pod_id or None,
}, indent=2), encoding="utf-8")
PY

  # Best-effort private HF backup if HF_TOKEN is set (never blocks Pod stop)
  if [[ -n "${HF_TOKEN:-}" && -n "$HF_REPO" ]]; then
    echo "[Phase D] Uploading ${OUT_ROOT} -> hf://${HF_REPO}/phase-d/ ..."
    "$PYTHON_BIN" - "$HF_REPO" "$OUT_ROOT" <<'PY' || echo "[WARN] HF upload failed; continuing to shutdown."
import os, sys
from huggingface_hub import HfApi
repo, local_dir = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    repo_id=repo,
    repo_type="dataset",
    folder_path=local_dir,
    path_in_repo="phase-d",
    commit_message="Phase D results backup",
)
print("[Phase D] HF upload complete.")
PY
  else
    echo "[INFO] HF_TOKEN not set; skipping HF upload (results remain on /workspace)."
  fi

  # Guaranteed Pod stop on completion or failure
  if [[ "$NO_STOP" == "1" ]]; then
    echo "[INFO] --no-stop set; Pod left running."
  elif [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "[Phase D] Stopping RunPod pod ${RUNPOD_POD_ID} ..."
    runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID" || echo "[WARN] runpodctl stop failed!"
  else
    echo "[INFO] RUNPOD_POD_ID not set; skipping pod stop."
  fi

  exit "$rc"
}
trap cleanup EXIT

echo "================================================================"
echo "[Phase D] Start: ${STARTED_UTC} | mode=${MODE} | max_hours=${MAX_HOURS}"
echo "[Phase D] Repo:  ${REPO_ROOT} ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[Phase D] Out:   ${OUT_ROOT}"
echo "[Phase D] Pod:   ${RUNPOD_POD_ID:-unset} | stop_on_exit=$([[ "$NO_STOP" == "1" ]] && echo no || echo yes)"
echo "================================================================"

# Auto-detect Gold's saved epoch-1 order.json for exact sp.full_order parity
GOLD_ORDER=""
CAND_ORDER="${ARTIFACTS_ROOT%/}/sparse-rewiring-production/c-attribution/sparse-rewiring/inputs/order.json"
if [[ -f "$CAND_ORDER" ]]; then
  GOLD_ORDER="$CAND_ORDER"
else
  FOUND_ORDER="$(find "$ARTIFACTS_ROOT" -maxdepth 5 -path "*sparse-rewiring*/inputs/order.json" 2>/dev/null | head -n 1 || true)"
  if [[ -n "$FOUND_ORDER" && -f "$FOUND_ORDER" ]]; then
    GOLD_ORDER="$FOUND_ORDER"
  fi
fi

if [[ -n "$GOLD_ORDER" ]]; then
  echo "[Phase D] Detected Gold order.json: ${GOLD_ORDER}"
else
  echo "[WARN] Gold order.json not found under ${ARTIFACTS_ROOT}; scripts will use deterministic seed-42 order."
fi

GOLD_TRAIN="${ARTIFACTS_ROOT%/}/sparse-rewiring-production/c-attribution/sparse-rewiring/inputs/training.items.json"
COHORT150="${ARTIFACTS_ROOT%/}/sparse-rewiring-production/c-attribution/sparse-rewiring/inputs/evaluation.items.json"

# 0. CPU Contract Preflight
echo ""
echo "[Step 0/4] Running pytest contract tests ..."
if [[ -n "$PYTEST_BIN" ]]; then
  "$PYTEST_BIN" tests/test_phase_d_contracts.py tests/test_rewire_module.py -v
else
  "$PYTHON_BIN" -m pytest tests/test_phase_d_contracts.py tests/test_rewire_module.py -v
fi

if [[ "$MODE" == "all" || "$MODE" == "wave1" ]]; then
  # 1. Stage 1: Per-Token CE/KL Decomposition
  echo ""
  echo "[Step 1/4] Stage 1: Per-Token CE/KL Decomposition ..."
  "$PYTHON_BIN" scripts/run_phase_d_ce_decomp.py \
    --model-dir "$MODEL_DIR" \
    --artifacts-root "$ARTIFACTS_ROOT" \
    --out-dir "${OUT_ROOT}/stage1_ce_decomp"

  # 2a/2b. Stage 2: Clean-Gold Data Gate + Raw-Gold Repro Gate + 2x Dense LoRA
  echo ""
  echo "[Step 2/4] Stage 2a/2b: Clean-Gold Data Gate & Dense LoRA ..."
  STAGE2_ORDER_ARGS=()
  if [[ -n "$GOLD_ORDER" ]]; then
    STAGE2_ORDER_ARGS+=(--order-json "$GOLD_ORDER")
  fi
  "$PYTHON_BIN" scripts/run_phase_d_clean_gold.py \
    --model-dir "$MODEL_DIR" \
    --train-items "$GOLD_TRAIN" \
    --cohort150-items "$COHORT150" \
    --out-dir "${OUT_ROOT}/stage2_clean_gold" \
    --stages gate,dense \
    "${STAGE2_ORDER_ARGS[@]}"

  # 2c. Stage 2: Clean-Gold Sparse L0 (Plain)
  echo ""
  echo "[Step 3/4] Stage 2c: Clean-Gold Sparse L0 (plain) ..."
  "$PYTHON_BIN" scripts/run_phase_d_clean_gold.py \
    --model-dir "$MODEL_DIR" \
    --train-items "$GOLD_TRAIN" \
    --cohort150-items "$COHORT150" \
    --out-dir "${OUT_ROOT}/stage2_clean_gold" \
    --stages sparse --sparse-variant plain \
    "${STAGE2_ORDER_ARGS[@]}"
fi

# 3. Stage 3: Three-Arm Reset-L0 & Random-K Controls
case "$MODE" in
  wave1) STAGE3_STAGES="arm_b" ;;
  all) STAGE3_STAGES="arm_b,primary,lr_probe" ;;
  stage3-rest) STAGE3_STAGES="primary,lr_probe" ;;
esac

if [[ -n "$GOLD_ORDER" ]]; then
  EXTRA_STAGE3_ARGS+=(--order-json-gold "$GOLD_ORDER")
fi
if [[ "$SKIP_LR_PROBE" == "1" ]]; then
  EXTRA_STAGE3_ARGS+=(--skip-lr-probe)
fi

echo ""
echo "[Step 4/4] Stage 3 (${STAGE3_STAGES}): Reset-L0 & Random-K Controls ..."
"$PYTHON_BIN" scripts/run_phase_d_random_k.py \
  --model-dir "$MODEL_DIR" \
  --artifacts-root "$ARTIFACTS_ROOT" \
  --out-dir "${OUT_ROOT}/stage3_random_k" \
  --regimes gold,k2 \
  --stages "$STAGE3_STAGES" \
  --m-layer "$M_LAYER" \
  --m-norm "$M_NORM" \
  --max-projected-hours "$MAX_HOURS" \
  "${EXTRA_STAGE3_ARGS[@]}"
