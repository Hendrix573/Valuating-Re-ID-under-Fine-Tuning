#!/usr/bin/env bash
# Shared settings / helpers. Every helper skips finished runs, so any stage script can be re-run
# after an interruption and continues where it stopped. Failed runs are listed in runs/FAILED.txt.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:-data}
WORKERS=${WORKERS:-8}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p runs results

# unlearning schedule: validate every EVAL_* steps (Market evals are cheap, MSMT galleries are 81k images)
STEPS_MARKET=${STEPS_MARKET:-600};  EVAL_MARKET=${EVAL_MARKET:-50}
STEPS_MSMT=${STEPS_MSMT:-1200};     EVAL_MSMT=${EVAL_MSMT:-100}
# unlearning lr per backbone. ViT: 3e-5 from the S1b sweep (De-ReID's 3e-4 collapses R1O).
# CLIP: assumption (its base training uses 5e-6); sweep {3e-6,1e-5,3e-5} before stage 3.
# Retention defaults (--rcr_weight 10 --rcr_bank 10) live in tools/unlearn.py and apply to every method.
LR_vit_in21k=${LR_vit_in21k:-3e-5}
LR_clip=${LR_clip:-1e-5}

base_train() {  # base_train <out> <split> <backbone> [extra train_base.py args]
  local out=$1 split=$2 bb=$3; shift 3
  if [ -f "$out/best.pt" ] && ls "$out"/best_eval_*.json >/dev/null 2>&1; then echo "[skip] $out"; return 0; fi
  mkdir -p "$out"
  $PY tools/train_base.py --split "$split" --backbone "$bb" --out "$out" --data_root "$DATA" \
      --workers "$WORKERS" --resume "$@" 2>&1 | tee -a "$out/stdout.txt" \
    || echo "$out" >> runs/FAILED.txt
}

unlearn() {  # unlearn <out> <split> <ckpt> <method> [extra unlearn.py args]
  local out=$1 split=$2 ckpt=$3 method=$4; shift 4
  if [ -f "$out/final.json" ]; then echo "[skip] $out"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  $PY tools/unlearn.py --split "$split" --ckpt "$ckpt" --method "$method" --out "$out" --data_root "$DATA" \
      --workers "$WORKERS" "$@" 2>&1 | tee "$out/stdout.txt" \
    || echo "$out" >> runs/FAILED.txt
}

sched() {  # sched <dataset-prefix> -> "--steps N --eval_every M"
  case $1 in
    market*) echo "--steps $STEPS_MARKET --eval_every $EVAL_MARKET" ;;
    msmt*)   echo "--steps $STEPS_MSMT --eval_every $EVAL_MSMT" ;;
    prcc*|cuhk*) echo "--steps $STEPS_MARKET --eval_every $EVAL_MARKET" ;;  # PRCC / CUHK03-NP are Market-sized
  esac
}

lr_of() { local v="LR_$1"; echo "--lr ${!v}"; }

base_ckpt() {  # base_ckpt <market|msmt|prcc|cuhk> <backbone> -> path of the shared P-unseen base model
  echo "runs/base/$1_$2/best.pt"
}
