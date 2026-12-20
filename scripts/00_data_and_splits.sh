#!/usr/bin/env bash
# Stage 0: extract archives and build every split file used in the paper (CPU only, a few minutes).
source "$(dirname "$0")/common.sh"
RAW=${RAW:-../raw_datasets}
$PY tools/prepare_data.py --raw_root "$RAW" --data_root "$DATA"
mkdir -p splits

mk() { local out=splits/$1.json; shift; [ -f "$out" ] && { echo "[skip] $out"; return; }
       $PY tools/make_splits.py --data_root "$DATA" --out "$out" "$@" > /dev/null && echo "[ok] $out"; }

# target-free splits for the shared P-unseen base models (same pretrain ids as every unseen split)
mk market_base_p0  --dataset market1501 --protocol unseen --num_targets 0
mk msmt_base_p0    --dataset msmt17     --protocol unseen --num_targets 0
mk prcc_base_p0    --dataset prcc       --protocol unseen --num_targets 0

# image-rich targets, matching the statistics implied by De-ReID's Table 1
MM="--min_images 30"; MS="--min_images 60"
for s in 0 1 2; do
  mk market_unseen_t25_s$s  --dataset market1501 --protocol unseen --num_targets 25  $MM --target_seed $s
  mk market_unseen_t50_s$s  --dataset market1501 --protocol unseen --num_targets 50  $MM --target_seed $s
  mk msmt_unseen_t50_s$s    --dataset msmt17     --protocol unseen --num_targets 50  $MS --target_seed $s
  mk msmt_unseen_t100_s$s   --dataset msmt17     --protocol unseen --num_targets 100 $MS --target_seed $s
  mk market_seen_t50_s$s    --dataset market1501 --protocol seen   --num_targets 50  --min_images 20 --target_seed $s
  # PRCC (cloth-changing): forget the target's camera-C photos (other outfit), query B vs gallery A
  mk prcc_unseen_t20_s$s    --dataset prcc       --protocol unseen --num_targets 20  --prcc_forget_cam C --target_seed $s
  # reverse direction: forget camera A (outfit 0), cloth-changing query C vs gallery B
  mk prcc_unseen_fA_t20_s$s --dataset prcc       --protocol unseen --num_targets 20  --prcc_forget_cam A --target_seed $s
done
# development split for tuning OUR method (never reported as a test result)
mk market_unseen_t50_s9   --dataset market1501 --protocol unseen --num_targets 50 $MM --target_seed 9
# scaling of the number of forgotten identities
mk market_unseen_t10_s0   --dataset market1501 --protocol unseen --num_targets 10  $MM
mk market_unseen_t100_s0  --dataset market1501 --protocol unseen --num_targets 100 $MM
mk msmt_unseen_t25_s0     --dataset msmt17     --protocol unseen --num_targets 25  $MS
mk msmt_unseen_t200_s0    --dataset msmt17     --protocol unseen --num_targets 200 $MS
# continual requests: 50 targets in 5 rounds of 10
mk market_unseen_t50_r5_s0 --dataset market1501 --protocol unseen --num_targets 50 $MM --rounds 5
# real occlusion attack: 20 extra Occluded-REID identities (forget whole-body, query occluded)
mk market_unseen_t50_oreid20_s0 --dataset market1501 --protocol unseen --num_targets 50 $MM --oreid_targets 20
# P-seen on MSMT
mk msmt_seen_t100_s0      --dataset msmt17     --protocol seen   --num_targets 100 --min_images 40
# P-seen on PRCC (targets are pretrain ids; their A/B photos are held out, C photos are forgotten)
mk prcc_seen_t20_s0       --dataset prcc       --protocol seen   --num_targets 20  --prcc_forget_cam C
