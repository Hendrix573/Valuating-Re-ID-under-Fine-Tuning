#!/usr/bin/env bash
# Stage 1 (P0, go/no-go): Market, ViT-B, P-unseen, 50 targets, seed 0, full attack suite.
# Question: do attacks recover identities "forgotten" by De-ReID and other baselines?
# Settings come from the S1b sweep on the dev split (scripts/11_p0_sweep.sh):
#   lr 3e-5, rcr_weight 10, rcr_bank 10, 600 steps, last step (the unlearn.py defaults).
# runs/p0 holds the first attempt (lr 3e-4, rcr 1): R1O collapsed, kept as evidence; this writes runs/p0b.
source "$(dirname "$0")/common.sh"
base_train runs/base/market_vit_in21k splits/market_base_p0.json vit_in21k --eval_every 5

CK=$(base_ckpt market vit_in21k)
SP=splits/market_unseen_t50_s0.json
R=runs/p0b/market_t50_s0
for m in rcr scrub dispersion tiu dereid; do
  unlearn $R/$m $SP "$CK" $m $(sched market)
done
# backup in case dereid's R1O (75.3 on the dev split) falls below 75 on the test split
unlearn $R/dereid_bank30 $SP "$CK" dereid $(sched market) --rcr_bank 30
$PY tools/summarize.py --runs runs/p0b --out results/p0b
$PY tools/show_curves.py --runs runs/p0b --min_r1o 75
cat results/p0b/table.md
