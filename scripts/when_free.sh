#!/usr/bin/env bash
# Wait until scripts/pick_gpu.sh finds a free GPU, then run the given stage on it (shared server; never force a busy GPU).
#   setsid nohup bash scripts/when_free.sh scripts/36_seen.sh > runs/x.out 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
until G=$(bash scripts/pick_gpu.sh 2>/dev/null); do sleep ${WAIT:-300}; done
echo "gpu=$G $(date -u '+%F %T') UTC"
CUDA_VISIBLE_DEVICES=$G bash "$@"
