#!/usr/bin/env bash
set -Eeuo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
python="$root/.venv/bin/python"
artifacts="$root/artifacts/v5-language-sft-5k-v1"
work="$artifacts/campaign-v1"
runtime="$artifacts/local-inference"
models="$work/models"
reports="$root/reports/v5-language-sft-5k-v1"
runs="$root/runs/v5-language-sft-5k-v1"
teacher="$runtime/Qwen3-4B-Q4_K_M.gguf"
reviewer="$models/Qwen3.5-4B-Q4_K_M.gguf"
mkdir -p "$work"
exec 9>"$work/.supervisor.lock"
flock -n 9 || exit 75
server_pid=
phase=setup

mark_phase() {
  phase="$1"
  printf '%s %s\n' "$(date -Is)" "$phase" > "$work/phase.tmp"
  mv "$work/phase.tmp" "$work/phase"
  printf '[%s] %s\n' "$(date -Is)" "$phase"
}

stop_server() {
  if [ -n "$server_pid" ]; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for attempt in $(seq 1 20); do
      if ! kill -0 "$server_pid" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "$server_pid" 2>/dev/null; then
      kill -KILL "$server_pid" 2>/dev/null || true
    fi
    wait "$server_pid" 2>/dev/null || true
    server_pid=
  fi
}

on_exit() {
  code=$?
  stop_server
  if [ "$code" -ne 0 ]; then
    printf '%s FAILED %s exit=%s\n' "$(date -Is)" "$phase" "$code" > "$work/phase.tmp"
    mv "$work/phase.tmp" "$work/phase"
  fi
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_server() {
  model="$1"
  port="$2"
  context="$3"
  slots="$4"
  logfile="$5"
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    printf 'Port %s already serves another inference process\n' "$port" >&2
    return 1
  fi
  noble="$runtime/noble/usr/lib/x86_64-linux-gnu"
  bin="$runtime/runtime/llama-b12810"
  cuda="$runtime/runtime/cudart-llama-b12810-bin-ubuntu-cuda-12.8-x64"
  (
    cd "$bin"
    exec env GGML_CUDA_DISABLE_GRAPHS=1 "$noble/ld-linux-x86-64.so.2" \
       --library-path "$noble:$bin:$cuda" "$bin/llama-server" -m "$model" \
       --host 127.0.0.1 --port "$port" -c "$context" -np "$slots" -b 256 -ub 256 -ngl 99 -fa off -t 4
  ) >> "$logfile" 2>&1 &
  server_pid=$!
  for attempt in $(seq 1 90); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      return
    fi
    kill -0 "$server_pid"
    sleep 2
  done
  printf 'Local inference did not become ready on port %s\n' "$port" >&2
  return 1
}

audit() {
  "$python" -u scripts/audit_v5_sft_local.py "$work" --previous "$artifacts/offline-batches" \
     --reviewer "$reviewer" --embedding "$models/bge-small-zh-v1.5" --stage "$@"
}

train_stage() {
  command="$1"
  directory="$2"
  resume=()
  if [ -f "$directory/state.pt" ] || [ -f "$directory/state.prev.pt" ]; then
    state=$("$python" - "$directory" <<'PYTHON'
from pathlib import Path
import sys

from minillm.checkpoint import load_training_state

for name in ("state.pt", "state.prev.pt"):
    path = Path(sys.argv[1]) / name
    if path.is_file():
        try:
            load_training_state(path, mmap=True)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
        else:
            print(name)
            break
else:
    raise SystemExit("Both recovery states are unavailable or invalid")
PYTHON
)
    resume=(--resume "$state")
  fi
  "$python" -u scripts/run_v5_language_sft_5k.py "$command" "${resume[@]}"
}

if [ ! -f "$work/collected/manifest.json" ]; then
  mark_phase generation
  start_server "$teacher" 18144 8192 8 "$work/generator-server.log"
  "$python" -u scripts/generate_v5_sft_local.py "$work/generation" --weights "$teacher"
  stop_server
  mark_phase collection
  audit collect
  exec /bin/bash "$0" 9>&-
fi
if [ ! -f "$artifacts/frozen/manifest.json" ]; then
  mark_phase review_calibration
  start_server "$reviewer" 18145 12288 6 "$work/reviewer-server.log"
  audit calibrate
  mark_phase independent_review
  audit review
  stop_server
  round=0
  while :; do
    if [ "$round" -gt 0 ]; then
      printf -v supplemental '%s/supplement-%03d' "$work" "$round"
      mark_phase "supplement_${round}_plan"
      audit plan-supplement --round "$round"
      if [ ! -f "$supplemental/collected/manifest.json" ]; then
        mark_phase "supplement_${round}_generation"
        start_server "$teacher" 18144 8192 8 "$work/generator-server.log"
        "$python" -u scripts/generate_v5_sft_local.py "$supplemental/generation" \
          --weights "$teacher" --batch-plan "$supplemental/plan.json"
        stop_server
        audit collect --round "$round"
      fi
      mark_phase "supplement_${round}_review"
      start_server "$reviewer" 18145 12288 6 "$work/reviewer-server.log"
      audit review --round "$round"
      stop_server
    fi
    mark_phase "semantic_screen_round_$round"
    PYTHONPATH="$work/deps${PYTHONPATH:+:$PYTHONPATH}" audit semantic --round "$round"
    mark_phase "semantic_pair_review_round_$round"
    start_server "$reviewer" 18145 12288 6 "$work/reviewer-server.log"
    audit semantic-review --round "$round"
    stop_server
    mark_phase "freeze_round_$round"
    if audit freeze --round "$round"; then
      break
    else
      status=$?
      if [ "$status" -ne 42 ]; then
        exit "$status"
      fi
    fi
    round=$((round + 1))
  done
fi
if [ ! -f "$artifacts/generalization/manifest.json" ]; then
  round=0
  while :; do
    mark_phase "generalization_generation_round_$round"
    start_server "$teacher" 18144 8192 8 "$work/generalization-generator-server.log"
    "$python" -u scripts/build_v5_sft_generalization.py generate "$work/generalization" \
      --weights "$teacher" --port 18144 --round "$round"
    stop_server
    mark_phase "generalization_review_round_$round"
    start_server "$reviewer" 18145 12288 6 "$work/generalization-reviewer-server.log"
    if PYTHONPATH="$work/deps${PYTHONPATH:+:$PYTHONPATH}" "$python" -u scripts/build_v5_sft_generalization.py review \
      "$work/generalization" --weights "$reviewer" --embedding "$models/bge-small-zh-v1.5" --port 18145 --round "$round"; then
      stop_server
      break
    else
      status=$?
      stop_server
      if [ "$status" -ne 42 ]; then
        exit "$status"
      fi
    fi
    round=$((round + 1))
  done
fi
if [ -f "$work/gpu-sft-not-before" ] && [ ! -f "$reports/training-complete.json" ]; then
  read -r not_before < "$work/gpu-sft-not-before"
  if ! [[ "$not_before" =~ ^[0-9]+$ ]]; then
    printf 'Invalid GPU SFT start timestamp in %s\n' "$work/gpu-sft-not-before" >&2
    exit 1
  fi
  if [ "$(date +%s)" -lt "$not_before" ]; then
    mark_phase waiting_for_scheduled_gpu_sft
    while [ "$(date +%s)" -lt "$not_before" ]; do
      remaining=$((not_before - $(date +%s)))
      if [ "$remaining" -gt 60 ]; then
        remaining=60
      fi
      if [ "$remaining" -gt 0 ]; then
        sleep "$remaining"
      fi
    done
  fi
fi
if [ ! -f "$reports/diagnostic-result/manifest.json" ]; then
  mark_phase diagnostic
  train_stage diagnose "$runs/diagnostic"
fi
if [ ! -f "$reports/training-complete.json" ]; then
  mark_phase training
  train_stage train "$runs/formal"
fi
mark_phase unseen_generation
"$python" -u scripts/evaluate_v5_sft_unseen.py generate
mark_phase unseen_review
start_server "$reviewer" 18145 12288 6 "$work/reviewer-server.log"
"$python" -u scripts/evaluate_v5_sft_unseen.py review --weights "$reviewer"
stop_server
mark_phase COMPLETE
