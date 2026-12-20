#!/usr/bin/env bash
# Stage 3d (2026-11-22): seeds 1, 2 on CUHK03-NP t50 and MSMT t50 (before only Market had 3 seeds), for the methods
# that actually forget + WDR + ours (+ rcr = the original model's per-split reference).
#   cuhk  uses the dev-selected schedule of S3c (results/cuhk_sched_<bb>.txt)   ~28 runs x 0.5h
#   msmt  same settings as S3 / S3b-F                                          ~28 runs x 2-3h
# PHASES selects a subset, e.g. PHASES="cuhk".
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"cuhk msmt"}
BBS=${BBS:-"vit_in21k clip"}
SEEDS_X=${SEEDS_X:-"1 2"}
OURS="--eot_views 0 --rode_layers feat --probe_adv 0 --lam1 0 --lam2 0 --sup_ret 1 --tamper_steps 3 --tamper_lr 3e-4 --tamper 3 --tamper_data pretrain"
has() { [[ " $PHASES " == *" $1 "* ]]; }
WD=$(cat results/wdr_lambda.txt 2>/dev/null | awk '{print $NF}'); WD=${WD:-0.1}

rows() {  # rows <bb> <split> <ckpt> <seed> <schedule + lr args...>
  local bb=$1 sp=$2 ck=$3 s=$4; shift 4
  for m in rcr dispersion tiu dereid; do
    unlearn runs/main/$bb/$sp/$m splits/$sp.json "$ck" $m "$@" --seed $s
  done
  unlearn runs/main/$bb/$sp/dereid_bank30 splits/$sp.json "$ck" dereid "$@" --seed $s --rcr_bank 30
  unlearn runs/main/$bb/$sp/ours splits/$sp.json "$ck" rode "$@" --seed $s $OURS
  unlearn runs/main/$bb/$sp/wdr splits/$sp.json "$ck" dispersion "$@" --seed $s --wdist "$WD"
}

if has cuhk; then
  for s in $SEEDS_X; do
    sp=cuhk_unseen_t50_s$s
    [ -f splits/$sp.json ] || $PY tools/make_splits.py --dataset cuhk03np --protocol unseen --data_root "$DATA" \
        --out splits/$sp.json --num_targets 50 --min_images 8 --target_seed $s > /dev/null \
      || { echo "split $sp" >> runs/FAILED.txt; continue; }
    for bb in $BBS; do
      set -- $(awk '{print $(NF-1), $NF}' results/cuhk_sched_$bb.txt 2>/dev/null)
      [ $# = 2 ] || { echo "no dev schedule for $bb" >> runs/FAILED.txt; continue; }
      rows $bb $sp "$(base_ckpt cuhk $bb)" $s --steps $2 --eval_every $(( $2 < 50 ? $2 : 50 )) --lr $1
    done
  done
fi

if has msmt; then
  for bb in $BBS; do
    for s in $SEEDS_X; do
      rows $bb msmt_unseen_t50_s$s "$(base_ckpt msmt $bb)" $s $(sched msmt) $(lr_of $bb)
    done
  done
fi

$PY tools/summarize.py --runs runs/main --out results/main
$PY tools/summarize.py --runs runs/main --out results/main_grouped --group
