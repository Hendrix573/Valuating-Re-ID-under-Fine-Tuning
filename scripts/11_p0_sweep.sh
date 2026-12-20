#!/usr/bin/env bash
# Stage 1b (after P0 showed R1O collapse at lr 3e-4 / 1e-4): learning-rate x RCR-weight sweep.
# Runs on the DEVELOPMENT split (target_seed 9) so that no hyper-parameter is tuned on test splits.
# Validation every 50 steps gives the whole step curve, so steps are chosen from the same runs:
#   python tools/show_curves.py --runs runs/p0_sweep --min_r1o 75
# Final suite is 'fast' (the full attack suite is only needed once the settings are fixed).
source "$(dirname "$0")/common.sh"
CK=$(base_ckpt market vit_in21k)
SP=splits/market_unseen_t50_s9.json
METHODS=${METHODS:-"dereid scrub dispersion tiu"}
LRS=${LRS:-"3e-6 1e-5 3e-5"}  # P0: 1e-4 and 3e-4 already collapse R1O within 50 steps
RCRW=${RCRW:-"1 10"}
STEPS=${STEPS:-600}; EVAL=${EVAL:-50}   # round 2 used EVAL=25: the best points sit at steps 50-100
BANKS=${BANKS:-"0"}   # anchor-bank retention weight; 0 = De-ReID's batch RCR only (try BANKS="1 10")
for m in $METHODS; do
  for lr in $LRS; do
    for w in $RCRW; do
      for b in $BANKS; do
        name=lr${lr}_rcr$w; [ "$b" != 0 ] && name=${name}_bank$b
        unlearn runs/p0_sweep/$m/$name $SP "$CK" $m --steps "$STEPS" --eval_every "$EVAL" \
          --lr "$lr" --rcr_weight "$w" --rcr_bank "$b" --final_suite fast
      done
    done
  done
done
$PY tools/show_curves.py --runs runs/p0_sweep --min_r1o 75 | tee results/p0_sweep.txt
