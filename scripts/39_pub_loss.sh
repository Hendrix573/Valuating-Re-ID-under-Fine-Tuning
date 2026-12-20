#!/usr/bin/env bash
# Stage P0-4 (2026-12-04, journal version): does forgetting live where the public ReID loss is curved (Proposition 1)?
# Uses only the official De-ReID runs of stage 38 (the checkpoints of the 122 main models were not kept):
#   ckpt    the official LoRA checkpoints along unlearning (every 20 epochs) merged into our format
#   random  norm-matched control: theta_0 + random noise with the same per-tensor ||delta|| as the final model
#   grid    clean R1O/R1T and benign fine-tuning (lr 1e-5, 50 steps, + 3-shot) for every checkpoint and the control
#   loss    L_pub (attacker's objective on fixed public batches) and ||theta - theta_0|| for all of them
# Prediction: forgetting (R1T drop) follows dL_pub, not ||delta|| (the random control has the same ||delta||), and the
# residual after benign fine-tuning stays near zero however large dL_pub was.
# Usage: CUDA_VISIBLE_DEVICES=<gpu> PHASES="ckpt random grid loss" DSETS="market msmt" bash scripts/39_pub_loss.sh
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"ckpt random grid loss"}
DSETS=${DSETS:-"market msmt"}
has() { [[ " $PHASES " == *" $1 "* ]]; }
declare -A FULL=([market]=market1501 [msmt]=msmt17)
declare -A EPOCHS=([market]="20 40 60 100 140 200 260" [msmt]="60 120 180 240")  # 300 = unlearned.pt (stage 38)

for d in $DSETS; do
  o=runs/official/$d; base=DeReID_pretrained_model/${FULL[$d]}_pretrained/transformer_120.pth
  mkdir -p $o/traj
  if has ckpt; then
    for e in ${EPOCHS[$d]}; do
      [ -f $o/traj/e$e.pt ] || $PY tools/official_dereid.py convert --base $base --lora $o/transformer_$e.pth \
          --out $o/traj/e$e.pt
    done
  fi
  if has random; then
    [ -f $o/traj/random.pt ] || $PY tools/pub_loss.py random --ref $o/original.pt --src $o/unlearned.pt \
        --out $o/traj/random.pt
  fi
  if has grid; then
    for m in $(for e in ${EPOCHS[$d]}; do echo e$e; done) random; do
      grep -q '"complete": true' $o/traj/grid_$m.json 2>/dev/null || $PY tools/relearn_eval.py \
          --split splits/${d}_official.json --ckpt $o/traj/$m.pt --data_root "$DATA" --workers "$WORKERS" \
          --acc_query_limit 0 --out $o/traj/grid_$m.json --grid_lrs 1e-5 --grid_steps 50 --grid_shots 3 \
        || echo "$o/traj grid $m" >> runs/FAILED.txt
    done
  fi
  if has loss; then
    $PY tools/pub_loss.py measure --split splits/${d}_official.json --ref $o/original.pt --data_root "$DATA" \
        --workers "$WORKERS" --out $o/traj/pub_loss.json \
        --ckpts $(for e in ${EPOCHS[$d]}; do echo $o/traj/e$e.pt; done) $o/unlearned.pt $o/traj/random.pt \
      || echo "$o/traj loss" >> runs/FAILED.txt
  fi
done
echo ALLDONE
