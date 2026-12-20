#!/usr/bin/env bash
# Stage 3c (2026-11-20): CUHK03-NP (labeled) as the third standard benchmark, reduced scope.
# CUHK03-NP has only 2 cameras per identity, so the split is image-level (make_splits.split_two_cams):
# half of each camera's images are forgotten, the rest are query/gallery.
#   prep  extract the archive, build splits
#   base  original models (both backbones)
#   dev   unlearning lr and steps per backbone on the dev split s9 (dispersion)
#   main  t50 s0: rcr / dispersion / tiu / dereid / dereid_bank30 / ours / wdr (lambda from S3b)
#   grid  cost-recovery grid for original / dispersion / ours
# PHASES selects a subset, e.g. PHASES="prep base".
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"prep base dev main grid"}
BBS=${BBS:-"vit_in21k clip"}
RAW=${RAW:-../raw_datasets}
OURS="--eot_views 0 --rode_layers feat --probe_adv 0 --lam1 0 --lam2 0 --sup_ret 1 --tamper_steps 3 --tamper_lr 3e-4 --tamper 3 --tamper_data pretrain"
has() { [[ " $PHASES " == *" $1 "* ]]; }
sp=cuhk_unseen_t50_s0
DEV_LRS_vit_in21k=${DEV_LRS_vit_in21k:-"3e-6 1e-5"}   # Market: 3e-5
DEV_LRS_clip=${DEV_LRS_clip:-"1e-6 3e-6"}             # Market: 1e-5

pick_sched() {  # pick_sched <bb> <lrs...>: (lr, steps) from the dev logs: R1O >= 80% of the original, then the
  # lowest forget R1 (ties: higher R1O); falls back to the max-R1O eval. Forgetting and R1O fall together on CUHK03-NP
  # at every lr (S3c diagnostics), so the number of steps is selected too (early stopping picked on the dev split).
  $PY - "$@" <<'X'
import json, os, sys
bb, best = sys.argv[1], None
for lr in sys.argv[2:]:
    f = f"runs/dev_cuhk/{bb}/lr{lr}/log.jsonl"
    if not os.path.exists(f):
        continue
    ev = [d for d in map(json.loads, open(f)) if "plain/acc/R1" in d and d.get("step")]
    ref = json.loads(open(f).readline())["plain/acc/R1"]
    for d in ev:
        r1o, fr1 = d["plain/acc/R1"], d["plain/fgt/R1"]
        ok = r1o >= 0.8 * ref
        print(f"{bb} lr {lr} step {d['step']}: R1O {r1o:.1f} (orig {ref:.1f}) forget R1 {fr1:.1f}", file=sys.stderr)
        key = (ok, (-fr1, r1o) if ok else (r1o,))
        if best is None or key > best[0]:
            best = (key, lr, d["step"])
print(f"{bb} unlearning lr steps = {best[1]} {best[2]}" if best else "")
X
}

stale_sched() {  # stale_sched <bb> <lr> <steps>: move t50 s0 rows trained with another schedule out of the way
  for d in runs/main/$1/$sp/*; do
    [ -f $d/final.json ] || continue
    case $(basename $d) in rcr|*_lr*) continue ;; esac   # rcr has no gradient (schedule-independent)
    old=$($PY -c "import json;a=json.load(open('$d/final.json'))['args'];print(a['lr'],a['steps'])")
    [ "$old" = "$(echo $2 $3 | awk '{print $1+0, $2}')" ] && continue
    set -- $1 $2 $3 $old; mv $d ${d}_lr$4_s$5 && echo "moved $d -> ${d}_lr$4_s$5"
  done
}

if has prep; then
  $PY tools/prepare_data.py --raw_root "$RAW" --data_root "$DATA" --only cuhk03np
  for a in "cuhk_base_p0 --num_targets 0" "$sp --num_targets 50 --min_images 8"; do
    set -- $a; out=splits/$1.json; shift
    [ -f "$out" ] || $PY tools/make_splits.py --dataset cuhk03np --protocol unseen --data_root "$DATA" --out "$out" "$@" \
      > /dev/null || { echo "split $out" >> runs/FAILED.txt; exit 1; }
  done
fi

if has base; then
  for bb in $BBS; do
    base_train runs/base/cuhk_$bb splits/cuhk_base_p0.json $bb --eval_every 5
  done
fi

if has dev; then
  # the Market lr collapses R1O on CUHK03-NP (59 -> 25 within 100 steps; the retain set is only 1.6k images),
  # so the unlearning lr is picked per backbone on a dev split (s9) with dispersion, like the WDR lambda
  [ -f splits/cuhk_unseen_t50_s9.json ] || $PY tools/make_splits.py --dataset cuhk03np --protocol unseen \
      --data_root "$DATA" --out splits/cuhk_unseen_t50_s9.json --num_targets 50 --min_images 8 --target_seed 9 > /dev/null
  for bb in $BBS; do
    v="DEV_LRS_$bb"; for lr in ${!v}; do
      grep -q '"step": 600, "suite"' runs/dev_cuhk/$bb/lr$lr/log.jsonl 2>/dev/null && continue  # logs are enough
      unlearn runs/dev_cuhk/$bb/lr$lr splits/cuhk_unseen_t50_s9.json "$(base_ckpt cuhk $bb)" dispersion \
        $(sched cuhk) --lr $lr --seed 0
    done
    pick_sched $bb ${!v} 2>> results/cuhk_dev_log.txt | tee results/cuhk_sched_$bb.txt
    stale_sched $bb $(awk '{print $(NF-1), $NF}' results/cuhk_sched_$bb.txt)
  done
fi

if has main; then
  WD=$(cat results/wdr_lambda.txt 2>/dev/null | awk '{print $NF}'); WD=${WD:-0.1}
  for bb in $BBS; do
    ck=$(base_ckpt cuhk $bb)
    set -- $(awk '{print $(NF-1), $NF}' results/cuhk_sched_$bb.txt 2>/dev/null)
    [ $# = 2 ] || { echo "no dev schedule for $bb" >> runs/FAILED.txt; continue; }
    eval "LR_$bb=$1"; S="--steps $2 --eval_every $(( $2 < 50 ? $2 : 50 ))"
    for m in rcr dispersion tiu dereid; do
      unlearn runs/main/$bb/$sp/$m splits/$sp.json "$ck" $m $S $(lr_of $bb) --seed 0
    done
    unlearn runs/main/$bb/$sp/dereid_bank30 splits/$sp.json "$ck" dereid $S $(lr_of $bb) --seed 0 --rcr_bank 30
    unlearn runs/main/$bb/$sp/ours splits/$sp.json "$ck" rode $S $(lr_of $bb) --seed 0 $OURS
    unlearn runs/main/$bb/$sp/wdr splits/$sp.json "$ck" dispersion $S $(lr_of $bb) --seed 0 --wdist "$WD"
  done
fi

if has grid; then
  for bb in $BBS; do
    lrs=1e-5,1e-4; [ $bb = clip ] && lrs=1e-5   # lr 1e-4 destroys CLIP (S3b-C)
    for m in original dispersion ours; do
      ck=runs/main/$bb/$sp/$m/final.pt; [ $m = original ] && ck=$(base_ckpt cuhk $bb)
      out=results/cost_recovery/${bb}_cuhk_$m.json
      [ -f "$ck" ] || continue
      $PY tools/relearn_eval.py --split splits/$sp.json --ckpt "$ck" --data_root "$DATA" \
          --workers "$WORKERS" --out "$out" --grid_lrs $lrs --grid_steps 50,200,1000 --grid_shots 3 \
        || echo "$out" >> runs/FAILED.txt
    done
  done
fi

$PY tools/summarize.py --runs runs/main --out results/main
$PY tools/summarize.py --runs runs/main --out results/main_grouped --group
