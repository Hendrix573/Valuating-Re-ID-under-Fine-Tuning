#!/usr/bin/env bash
# Stage 2: all original models + the hardness-stratified split (needs the Market base model).
source "$(dirname "$0")/common.sh"
base_train runs/base/market_vit_in21k splits/market_base_p0.json vit_in21k --eval_every 5
base_train runs/base/market_clip      splits/market_base_p0.json clip      --eval_every 5
base_train runs/base/msmt_vit_in21k   splits/msmt_base_p0.json   vit_in21k --eval_every 10
base_train runs/base/msmt_clip        splits/msmt_base_p0.json   clip      --eval_every 10
base_train runs/base/prcc_vit_in21k   splits/prcc_base_p0.json   vit_in21k --eval_every 5
base_train runs/base/prcc_clip        splits/prcc_base_p0.json   clip      --eval_every 5
# P-seen: the targets are in the pretraining set, so every P-seen split has its own original model
for s in $SEEDS; do
  base_train runs/base/market_seen_s${s}_vit_in21k splits/market_seen_t50_s$s.json vit_in21k --eval_every 5
done
base_train runs/base/msmt_seen_s0_vit_in21k splits/msmt_seen_t100_s0.json vit_in21k --eval_every 10
base_train runs/base/prcc_seen_s0_vit_in21k splits/prcc_seen_t20_s0.json  vit_in21k --eval_every 5

# targets stratified into easy / medium / hard thirds by neighbourhood hardness under the base model
[ -f splits/market_unseen_t48_hard_s0.json ] || $PY tools/make_splits.py --dataset market1501 --protocol unseen \
  --num_targets 48 --min_images 30 --hardness_ckpt "$(base_ckpt market vit_in21k)" \
  --data_root "$DATA" --out splits/market_unseen_t48_hard_s0.json > /dev/null
