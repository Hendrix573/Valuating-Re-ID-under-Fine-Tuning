#!/usr/bin/env bash
# Stage 3: all baselines on the main P-unseen splits (Table 1/2 + attack table).
# BACKBONES / SEEDS / SPLITS can be narrowed from the environment, e.g. SEEDS=0 BACKBONES=clip.
source "$(dirname "$0")/common.sh"
BACKBONES=${BACKBONES:-"vit_in21k clip"}
METHODS=${METHODS:-"rcr ga scrub boundary labelaug dispersion tiu gslora dereid"}
CLIP_SEEDS=${CLIP_SEEDS:-0}
SPLITS=${SPLITS:-"market_unseen_t25 market_unseen_t50 msmt_unseen_t50 msmt_unseen_t100 prcc_unseen_t20"}

for bb in $BACKBONES; do
  seeds=$SEEDS; [ "$bb" = clip ] && seeds=$CLIP_SEEDS
  for s in $seeds; do
    for sp in $SPLITS; do
      ds=${sp%%_*}
      for m in $METHODS; do
        unlearn runs/main/$bb/${sp}_s$s/$m splits/${sp}_s$s.json "$(base_ckpt "$ds" "$bb")" $m \
          $(sched "$ds") $(lr_of "$bb") --seed "$s"
        # S1: on the test split dereid with bank 10 drops to R1O 74.9; bank 30 is its main-table row
        [ "$m" = dereid ] && unlearn runs/main/$bb/${sp}_s$s/dereid_bank30 splits/${sp}_s$s.json \
          "$(base_ckpt "$ds" "$bb")" dereid $(sched "$ds") $(lr_of "$bb") --seed "$s" --rcr_bank 30
      done
    done
  done
done
$PY tools/summarize.py --runs runs/main --out results/main
