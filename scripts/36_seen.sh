#!/usr/bin/env bash
# Stage 3f (2026-11-28): P-seen vs P-held control on the same identities (the test that §6/§9 of the paper leave open).
#   P-seen  targets are pretraining identities: their forget-camera images were in the original model's training set
#           (base models runs/base/market_seen_s<s>_vit_in21k from S2).
#   P-held  same targets, forget set, queries and gallery, but every target image is removed from pretraining
#           (tools/held_split.py), so the original model never saw them -- the P-unseen situation on the same people.
# If unlearning a *learned* identity is harder to undo than a suppressed-generalization one, P-seen should keep more
# forgetting under benign fine-tuning (relearn_ctrl, cost-recovery grid) than P-held.
#   base  P-held original models (Market ViT, ~0.5 h each)
#   main  rcr / dispersion / dereid / ours on both protocols, seeds 0-2, full attack suite (~0.6 h each)
#   grid  cost-recovery grid (lr {1e-5,1e-4} x steps {50,200,1000}, k=3 + benign) on seed 0
#   diag  weight-space diagnostics on seed 0
# Benign / probe data exclude the targets (reid.attacks.public_items), which matters only under P-seen.
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"base main grid diag"}
OURS="--eot_views 0 --rode_layers feat --probe_adv 0 --lam1 0 --lam2 0 --sup_ret 1 --tamper_steps 3 --tamper_lr 3e-4 --tamper 3 --tamper_data pretrain"
METHODS="rcr dispersion dereid ours"
has() { [[ " $PHASES " == *" $1 "* ]]; }
mkdir -p results/seen/cost_recovery results/seen/weight_diag

ck() { echo "runs/base/market_$1_s$2_vit_in21k/best.pt"; }  # ck <seen|held> <seed>

if has base; then
  for s in $SEEDS; do
    [ -f splits/market_held_t50_s$s.json ] || $PY tools/held_split.py splits/market_seen_t50_s$s.json \
      splits/market_held_t50_s$s.json
    base_train runs/base/market_held_s${s}_vit_in21k splits/market_held_t50_s$s.json vit_in21k --eval_every 5
  done
fi

if has main; then
  for s in $SEEDS; do
    for p in seen held; do
      sp=market_${p}_t50_s$s
      for m in $METHODS; do
        case $m in ours) mm=rode; ex=$OURS ;; *) mm=$m; ex="" ;; esac
        unlearn runs/seen/$sp/$m splits/$sp.json "$(ck $p $s)" $mm $(sched market) $(lr_of vit_in21k) --seed $s $ex
      done
    done
  done
  $PY tools/summarize.py --runs runs/seen --out results/seen
fi

grid() {  # grid <ckpt> <split> <out>
  [ -f "$1" ] && [ ! -f "$3.done" ] || return 0
  $PY tools/relearn_eval.py --split "$2" --ckpt "$1" --data_root "$DATA" --workers "$WORKERS" --out "$3" \
      --grid_lrs 1e-5,1e-4 --grid_steps 50,200,1000 --grid_shots 3 && touch "$3.done" || echo "$3" >> runs/FAILED.txt
}

if has grid; then
  for p in seen held; do
    sp=market_${p}_t50_s0
    grid "$(ck $p 0)" splits/$sp.json results/seen/cost_recovery/${p}_original.json
    for m in dispersion dereid ours; do
      grid runs/seen/$sp/$m/final.pt splits/$sp.json results/seen/cost_recovery/${p}_$m.json
    done
  done
fi

if has diag; then
  for p in seen held; do
    $PY tools/weight_diag.py --runs runs/seen/market_${p}_t50_s0 --data_root "$DATA" --workers "$WORKERS" \
        --out results/seen/weight_diag/$p.json || echo "weight_diag $p" >> runs/FAILED.txt
  done
fi
