#!/bin/bash
# User-level supervisor. Keep the GPU exclusive to either the judge or MiniLLM.
set -euo pipefail
base=artifacts/v5-auto-100m
run=runs/v5-auto-100m
report=reports/v5-auto-100m
mkdir -p "$base" "$report"
exec 9>"$base/campaign.lock"
flock -n 9 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python="$PWD/.venv/bin/python"
runner=scripts/run_v5_language_pretrain_100m.py
phase() {
    echo "$(date -Is) $1" | tee -a "$base/phases.log"
}
stop_judge() {
    if [[ -n "${judge_pid:-}" ]];then
        kill "$judge_pid" 2>/dev/null || true
        wait "$judge_pid" || true
        unset judge_pid
    fi
}
trap stop_judge EXIT
start_judge() {
    bash scripts/v5_review_server.sh >>"$base/judge-server.log" 2>&1 &
    judge_pid=$!
    for i in {1..180}; do
        kill -0 "$judge_pid"
        if curl --max-time 3 -fs http://127.0.0.1:18923/health >/dev/null;then return;fi
        sleep 2
    done
    return 1
}
if [[ ! -f "$base/frozen/manifest.json" ]];then
    phase inventory
    (
        while systemctl --user is-active --quiet v5-100m-inventory.service; do sleep 10;done
        "$python" -u "$runner" inventory >>"$base/inventory.log" 2>&1
    ) &
    loader=$!
    phase audit
    start_judge
    "$python" -u "$runner" follow >>"$base/model-review.log" 2>&1 &
    reviewer=$!
    while kill -0 "$loader" 2>/dev/null && kill -0 "$reviewer" 2>/dev/null;do
        kill -0 "$judge_pid"
        sleep 10
    done
    if ! kill -0 "$loader" 2>/dev/null;then
        wait "$loader"
        wait "$reviewer"
    else
        wait "$reviewer"
        wait "$loader"
    fi
    stop_judge
    phase freeze
    "$python" -u "$runner" freeze
fi
# A suspend-related Xid 154 requires a host reboot. Keep the queue intact.
while ! "$python" -c 'import torch; assert torch.cuda.is_available(); torch.empty(1,device="cuda")';do
    phase waiting-for-cuda
    sleep 300
done
phase train
"$python" -u "$runner" execute
phase evaluate
"$python" -u "$runner" evaluate
phase score
start_judge
"$python" -u "$runner" score
stop_judge
phase report
"$python" -u scripts/report_v5_auto.py
phase completed
