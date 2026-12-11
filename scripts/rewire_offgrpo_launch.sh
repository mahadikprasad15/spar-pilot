#!/usr/bin/env bash
# Launch the Offline-GRPO sparse-rewiring chain with its independent crash-rescue watchdog (no time caps).
#
#   scripts/rewire_offgrpo_launch.sh <sealed launch_record.json> <local work dir> <volume dir> \
#       [--only-arm <arm>] [--gate-receipt <path>] [--scout-arm-dir <path>] [--stop-pod]
#
# The Pod is left running unless --stop-pod is given: the runner still copies, exports and verifies,
# and the watchdog still rescues a crashed run's sealed outputs, but neither requests a Pod stop.
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $0 <sealed launch_record.json> <local work dir> <volume dir> [--only-arm <arm>] [--gate-receipt <path>] [--scout-arm-dir <path>] [--stop-pod]" >&2
  exit 2
fi

record=$1 local_dir=$2 volume=$3
shift 3

only_arm=""
gate_receipt=""
scout_arm_dir=""
reuse_references=""
reuse_qualification=""
stop_flag=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --only-arm)
      [ "$#" -ge 2 ] || { echo "--only-arm requires a value" >&2; exit 2; }
      only_arm=$2; shift 2 ;;
    --gate-receipt)
      [ "$#" -ge 2 ] || { echo "--gate-receipt requires a value" >&2; exit 2; }
      gate_receipt=$2; shift 2 ;;
    --scout-arm-dir)
      [ "$#" -ge 2 ] || { echo "--scout-arm-dir requires a value" >&2; exit 2; }
      scout_arm_dir=$2; shift 2 ;;
    --reuse-references)
      [ "$#" -ge 2 ] || { echo "--reuse-references requires a value" >&2; exit 2; }
      reuse_references=$2; shift 2 ;;
    --reuse-qualification)
      [ "$#" -ge 2 ] || { echo "--reuse-qualification requires a value" >&2; exit 2; }
      reuse_qualification=$2; shift 2 ;;
    --stop-pod)
      stop_flag=--stop-pod; shift ;;
    *)
      echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=${PY:-python}

not_started() {
  {
    echo
    echo "=================================================================================="
    echo "NO RUN STARTED: $1"
    echo "This Pod is still running and billing. Fix the problem and relaunch, or stop it with:"
    echo "    runpodctl stop pod ${RUNPOD_POD_ID:-<pod id>}"
    echo "=================================================================================="
  } >&2
  exit 1
}

[ -f "$record" ] || not_started "no launch record at $record"
mkdir -p "$local_dir" || not_started "cannot create $local_dir"
if [ "$stop_flag" = --stop-pod ]; then
  [ -n "${RUNPOD_POD_ID:-}" ] || not_started "--stop-pod requires RUNPOD_POD_ID to be set in the environment"
  $PY -c 'import json, os, sys; r=json.load(open(sys.argv[1])); pid=r.get("pod_id"); obs=os.environ.get("RUNPOD_POD_ID",""); sys.exit(0 if pid and pid == obs else 1)' "$record" \
    || not_started "--stop-pod refused: launch record pod_id does not match RUNPOD_POD_ID=$RUNPOD_POD_ID"
fi

only_arm_args=()
if [ -n "$only_arm" ]; then
  only_arm_args+=(--only-arm "$only_arm")
fi

run_args=("${only_arm_args[@]}")
if [ -n "$gate_receipt" ]; then
  run_args+=(--gate-receipt "$gate_receipt")
fi
if [ -n "$scout_arm_dir" ]; then
  run_args+=(--scout-arm-dir "$scout_arm_dir")
fi
if [ -n "$reuse_references" ]; then
  run_args+=(--reuse-references "$reuse_references")
fi
if [ -n "$reuse_qualification" ]; then
  run_args+=(--reuse-qualification "$reuse_qualification")
fi
if [ -n "$stop_flag" ]; then
  run_args+=(--stop-pod)
fi

exec 9>"$local_dir/launch.lock"
flock -n 9 || not_started "another launch on this Pod holds $local_dir/launch.lock (is a run already going in tmux?)"

$PY -m pilot_eval.rewire_offgrpo_launch precheck --record "$record" --local "$local_dir" --volume "$volume" "${only_arm_args[@]}" \
  || not_started "precheck refused the launch record or found another writer (message above)"

paths=$($PY -m pilot_eval.rewire_offgrpo_launch paths --record "$record" --local "$local_dir" --volume "$volume" "${only_arm_args[@]}") \
  || not_started "could not read the run paths from the record"

info=$($PY -c 'import json,sys; p=json.loads(sys.argv[1]); s=[c.replace(" ", "\x1f") for c in p["stop"]]; print(p["chain_dir"], s[0], s[1], p["copy_timeout"], p["stop_timeout"])' "$paths") \
  || not_started "could not parse the run paths"
read -r chain_dir stop1 stop2 copy_t stop_t <<<"$info"
manual_stop=${stop1//$'\x1f'/ }

if [ "$stop_flag" != --stop-pod ]; then
  stop1="echo 'Pod left running (launched without --stop-pod)'; false"
  stop2=$stop1
fi
mkdir -p "$chain_dir" || not_started "cannot create $chain_dir"

owner="$chain_dir/watchdog_owner"
token="$(hostname)-$$-$(date +%s)-$RANDOM"
printf '%s\n' "$token" > "$owner"

$PY -m pilot_eval.rewire_offgrpo_launch run --record "$record" --local "$local_dir" --volume "$volume" "${run_args[@]}" \
  > >(tee -a "$local_dir/chain.stdout.log" "$chain_dir/console.log") 2>&1 &
chain_pid=$!

watchdog_copy_cmd=$(printf '%q -m pilot_eval.rewire_offgrpo_launch watchdog-copy --record %q --local %q --volume %q' "$PY" "$record" "$local_dir" "$volume")
if [ -n "$only_arm" ]; then
  watchdog_copy_cmd+=" $(printf -- '--only-arm %q' "$only_arm")"
fi

WATCHDOG_COPY="$watchdog_copy_cmd" \
WATCHDOG_STOP_1="${stop1//$'\x1f'/ }" WATCHDOG_STOP_2="${stop2//$'\x1f'/ }" \
WATCHDOG_SUMMARY="$chain_dir/watchdog_summary.json" WATCHDOG_PROGRESS="$chain_dir/progress.json" \
WATCHDOG_HANDLED="$chain_dir/last_attempt_end.json" WATCHDOG_STOP_REQUIRES_COPY=1 \
  setsid nohup bash scripts/attribution_watchdog.sh none "$chain_pid" "$chain_dir/done" \
  120 "$copy_t" "$stop_t" "$owner" "$token" >> "$chain_dir/watchdog.log" 2>&1 < /dev/null &

echo "chain pid $chain_pid; watchdog deadline disabled (no time caps); volume state $chain_dir"
[ "$stop_flag" = --stop-pod ] && echo "the Pod stops after a complete verified backup" \
  || echo "the Pod stays running at the end; stop it yourself: $manual_stop"
wait "$chain_pid"
