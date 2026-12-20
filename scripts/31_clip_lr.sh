#!/usr/bin/env bash
# Stage 3b: CLIP unlearning lr sweep before the CLIP rows of the main table (LR_clip in common.sh is an assumption).
# dereid / dispersion on Market t50 s0 at {3e-6, 1e-5, 3e-5}; pick by the S1b rule (R1O >= 75, best H), then
#   LR_clip=<lr> SEEDS=0 BACKBONES=clip SPLITS="market_unseen_t50 msmt_unseen_t50 prcc_unseen_t20" bash scripts/30_baselines.sh
source "$(dirname "$0")/common.sh"
LRS=${LRS:-"3e-6 1e-5 3e-5"}
sp=market_unseen_t50
for lr in $LRS; do
  for m in dereid dispersion; do
    unlearn runs/clip_lr/${sp}_s0/${m}_lr$lr splits/${sp}_s0.json "$(base_ckpt market clip)" $m \
      $(sched market) --lr "$lr" --seed 0
  done
done
$PY tools/summarize.py --runs runs/clip_lr --out results/clip_lr
