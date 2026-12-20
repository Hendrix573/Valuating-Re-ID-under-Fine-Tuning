#!/usr/bin/env bash
# Stage 3b (2026-11-18, after the literature check; replaces S5 full / S6 / most of S7).
# The paper is now attack/analysis-first. Closest prior work: 'From Dormant to Deleted' (Siddiqui et al. 2025,
# classification: retain-only fine-tuning restores unlearned examples; defence Weight Dist Reg) and the Prototypical
# Relearning Attack (Ha et al. 2025, classification / faces). Nobody has tested ReID (retrieval, unseen identities).
# Phases (single GPU, sequential, every step skips finished work):
#   A  weight-space diagnostics of the existing Market t50 checkpoints (eval only)
#   B  new rows on Market t50 s0: WDR baseline (lambda picked on dev split s9), ours (tt3_pub), dereid made stronger
#   C  cost-recovery grid (lr x steps, k=3 and benign control) on Market t50 s0 (eval only)
#   D  PRCC forget-A split (cloth-changing queries)
#   E  seeds 1, 2 on Market t50 for the methods that actually forget
#   F  MSMT t50: ours + WDR
# PHASES selects a subset, e.g. PHASES="A B".
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"A B C D E F"}
BBS="vit_in21k clip"
KEY="rcr dispersion tiu dereid"   # methods with real forgetting (+ rcr as the no-forgetting reference)
OURS="--eot_views 0 --rode_layers feat --probe_adv 0 --lam1 0 --lam2 0 --sup_ret 1 --tamper_steps 3 --tamper_lr 3e-4 --tamper 3 --tamper_data pretrain"
WD_LAMBDAS=${WD_LAMBDAS:-"0.03 0.1 0.3 1 3"}  # 0.3 already drops dev R1O to 64 (1: 23, 3: 1)
has() { [[ " $PHASES " == *" $1 "* ]]; }
mkdir -p results/weight_diag results/cost_recovery

pick_wd() {  # best lambda on the dev split: R1O >= 75, max worst_Hu (falls back to the max-R1O run)
  $PY - "$@" <<'X'
import json, os, sys
best = None
for lam in sys.argv[1:]:
    f = f"runs/dev_wdr/market_t50_s9/wd{lam}/final.json"
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    r1o, hu = d["res"]["attacks"]["plain"]["acc"]["R1"], d["summary"]["worst"]["H_util"]
    key = (r1o >= 75, hu if r1o >= 75 else r1o)
    if best is None or key > best[0]:
        best = (key, lam)
print(best[1] if best else "1")
X
}

stale_wdr() {  # move wdr rows trained with another lambda out of the way (renamed wdr_l<lambda>)
  for d in runs/main/*/*/wdr; do
    [ -f $d/final.json ] || continue
    old=$($PY -c "import json;print(json.load(open('$d/final.json'))['args']['wdist'])")
    $PY -c "import sys;sys.exit(abs(float('$old')-float('$1'))<1e-12)" && mv $d ${d}_l$old && echo "moved $d -> ${d}_l$old"
  done
}

grid() {  # grid <ckpt> <split> <out>
  [ -f "$1" ] || return 0
  $PY tools/relearn_eval.py --split "$2" --ckpt "$1" --data_root "$DATA" --workers "$WORKERS" --out "$3" \
      --grid_lrs 1e-5,1e-4 --grid_steps 50,200,1000 --grid_shots 3 || echo "$3" >> runs/FAILED.txt
}

if has A; then
  for bb in $BBS; do
    $PY tools/weight_diag.py --runs runs/main/$bb/market_unseen_t50_s0 --data_root "$DATA" --workers "$WORKERS" \
        --out results/weight_diag/${bb}_market_t50.json || echo "weight_diag $bb" >> runs/FAILED.txt
  done
fi

if has B; then
  for lam in $WD_LAMBDAS; do
    unlearn runs/dev_wdr/market_t50_s9/wd$lam splits/market_unseen_t50_s9.json "$(base_ckpt market vit_in21k)" \
      dispersion $(sched market) $(lr_of vit_in21k) --wdist "$lam"
  done
  WD=$(pick_wd $WD_LAMBDAS); echo "WDR lambda = $WD" | tee results/wdr_lambda.txt
  stale_wdr "$WD"
  for bb in $BBS; do
    sp=market_unseen_t50_s0
    unlearn runs/main/$bb/$sp/wdr splits/$sp.json "$(base_ckpt market $bb)" dispersion $(sched market) \
      $(lr_of $bb) --seed 0 --wdist "$WD"
    unlearn runs/main/$bb/$sp/ours splits/$sp.json "$(base_ckpt market $bb)" rode $(sched market) \
      $(lr_of $bb) --seed 0 $OURS
  done
  # De-ReID paper reports R1T 12.0 on Market; ours is 35.8 -> show that stronger forgetting is just as recoverable
  for lr in 1e-4 3e-4; do
    unlearn runs/main/vit_in21k/market_unseen_t50_s0/dereid_lr$lr splits/market_unseen_t50_s0.json \
      "$(base_ckpt market vit_in21k)" dereid $(sched market) --lr $lr --seed 0
  done
  for bb in $BBS; do
    $PY tools/weight_diag.py --runs runs/main/$bb/market_unseen_t50_s0 --data_root "$DATA" --workers "$WORKERS" \
        --out results/weight_diag/${bb}_market_t50.json || echo "weight_diag $bb" >> runs/FAILED.txt
  done
fi

if has C; then
  sp=market_unseen_t50_s0
  for bb in $BBS; do
    grid "$(base_ckpt market $bb)" splits/$sp.json results/cost_recovery/${bb}_original.json
    for m in $KEY dereid_bank30 ours wdr dereid_lr1e-4 dereid_lr3e-4; do
      grid runs/main/$bb/$sp/$m/final.pt splits/$sp.json results/cost_recovery/${bb}_$m.json
    done
  done
fi

if has D; then
  for bb in $BBS; do
    sp=prcc_unseen_fA_t20_s0
    for m in $KEY; do
      unlearn runs/cloth/$bb/$sp/$m splits/$sp.json "$(base_ckpt prcc $bb)" $m $(sched prcc) $(lr_of $bb) --seed 0
    done
    unlearn runs/cloth/$bb/$sp/ours splits/$sp.json "$(base_ckpt prcc $bb)" rode $(sched prcc) $(lr_of $bb) \
      --seed 0 $OURS
  done
  $PY tools/summarize.py --runs runs/cloth --out results/cloth
fi

if has E; then
  WD=$(cat results/wdr_lambda.txt 2>/dev/null | awk '{print $NF}'); WD=${WD:-1}
  for bb in $BBS; do
    for s in 1 2; do
      sp=market_unseen_t50_s$s
      for m in $KEY; do
        unlearn runs/main/$bb/$sp/$m splits/$sp.json "$(base_ckpt market $bb)" $m $(sched market) $(lr_of $bb) --seed $s
      done
      unlearn runs/main/$bb/$sp/dereid_bank30 splits/$sp.json "$(base_ckpt market $bb)" dereid $(sched market) \
        $(lr_of $bb) --seed $s --rcr_bank 30
      unlearn runs/main/$bb/$sp/ours splits/$sp.json "$(base_ckpt market $bb)" rode $(sched market) \
        $(lr_of $bb) --seed $s $OURS
      unlearn runs/main/$bb/$sp/wdr splits/$sp.json "$(base_ckpt market $bb)" dispersion $(sched market) \
        $(lr_of $bb) --seed $s --wdist "$WD"
    done
  done
fi

if has F; then
  WD=$(cat results/wdr_lambda.txt 2>/dev/null | awk '{print $NF}'); WD=${WD:-1}
  for bb in $BBS; do
    sp=msmt_unseen_t50_s0
    unlearn runs/main/$bb/$sp/ours splits/$sp.json "$(base_ckpt msmt $bb)" rode $(sched msmt) $(lr_of $bb) \
      --seed 0 $OURS
    unlearn runs/main/$bb/$sp/wdr splits/$sp.json "$(base_ckpt msmt $bb)" dispersion $(sched msmt) $(lr_of $bb) \
      --seed 0 --wdist "$WD"
  done
fi

$PY tools/summarize.py --runs runs/main --out results/main
$PY tools/summarize.py --runs runs/main --out results/main_grouped --group
