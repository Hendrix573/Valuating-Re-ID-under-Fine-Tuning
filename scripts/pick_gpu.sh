#!/usr/bin/env bash
# Print the index of a free GPU on the shared server (most free memory, >= MIN_FREE MiB free and
# utilisation <= MAX_UTIL %), or exit 1 if none. Always run before launching a job:
#   G=$(bash scripts/pick_gpu.sh) && CUDA_VISIBLE_DEVICES=$G bash scripts/<stage>.sh <part>
MIN_FREE=${MIN_FREE:-22000}; MAX_UTIL=${MAX_UTIL:-10}
nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits \
  | awk -F', *' -v m="$MIN_FREE" -v u="$MAX_UTIL" '($2-$3)>=m && $4<=u {print ($2-$3), $1}' \
  | sort -nr | head -1 | awk '{print $2}' | grep . || { echo "no free GPU" >&2; exit 1; }
