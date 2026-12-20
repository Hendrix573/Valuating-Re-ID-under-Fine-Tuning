#!/usr/bin/env bash
# Stage 3g (2026-11-28): fill the gaps in the paper's tables (after 36_seen.sh).
#   prcc   PRCC forget-A (Tab. prcc) seeds 1, 2: rcr / dispersion / tiu / dereid / ours / saner      ~24 runs x 0.5 h
#   cuhkd  SANER schedule on the CUHK03-NP dev split s9 (lr {1e-4,3e-5,1e-5}, up to 1200 steps)       ~6 x 0.5 h
#   cuhk   SANER on CUHK03-NP t50 s0-2                                                                  ~6 x 0.5 h
#   msmt   SANER on MSMT17 t50 s0-2 (Market schedule; other methods also share their Market lr)       ~6 x 2.5 h
#   prccc  PRCC forget-C (quoted in §7) seeds 1, 2: rcr / dispersion / tiu / dereid                    ~16 x 0.5 h
# PHASES selects a subset, e.g. PHASES="prcc".
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"prcc cuhkd cuhk msmt prccc"}
BBS=${BBS:-"vit_in21k clip"}
SEEDS_X=${SEEDS_X:-"1 2"}
OURS="--eot_views 0 --rode_layers feat --probe_adv 0 --lam1 0 --lam2 0 --sup_ret 1 --tamper_steps 3 --tamper_lr 3e-4 --tamper 3 --tamper_data pretrain"
has() { [[ " $PHASES " == *" $1 "* ]]; }

sched_of() {  # sched_of <file>: "--lr X --steps N --eval_every M" from a dev pick ("... <lr> <steps>")
  set -- $(awk '{print $(NF-1), $NF}' "$1" 2>/dev/null)
  [ $# = 2 ] && echo "--lr $1 --steps $2 --eval_every $(( $2 < 100 ? $2 : 100 ))"
}

pick_sched() {  # pick_sched <dev dir> <bb> <lrs...>: same rule as 35_saner.sh (R1O >= 90% of original, lowest R1T)
  $PY - "$@" <<'X'
import json, os, sys
root, bb, best = sys.argv[1], sys.argv[2], None
for lr in sys.argv[3:]:
    f = f"{root}/{bb}/lr{lr}/log.jsonl"
    if not os.path.exists(f):
        continue
    ev = [d for d in map(json.loads, open(f)) if "plain/acc/R1" in d and d.get("step")]
    ref = json.loads(open(f).readline())["plain/acc/R1"]
    for d in ev:
        r1o, fr1 = d["plain/acc/R1"], d["plain/fgt/R1"]
        ok = r1o >= 0.9 * ref
        print(f"{bb} lr {lr} step {d['step']}: R1O {r1o:.1f} (orig {ref:.1f}) forget R1 {fr1:.1f}", file=sys.stderr)
        key = (ok, (-fr1, r1o) if ok else (r1o,))
        if best is None or key > best[0]:
            best = (key, lr, d["step"])
print(f"{bb} saner lr steps = {best[1]} {best[2]}" if best else "")
X
}

if has prcc; then
  for s in $SEEDS_X; do
    sp=prcc_unseen_fA_t20_s$s
    for bb in $BBS; do
      ckp="$(base_ckpt prcc $bb)"
      for m in rcr dispersion tiu dereid; do
        unlearn runs/cloth/$bb/$sp/$m splits/$sp.json "$ckp" $m $(sched prcc) $(lr_of $bb) --seed $s
      done
      unlearn runs/cloth/$bb/$sp/ours splits/$sp.json "$ckp" rode $(sched prcc) $(lr_of $bb) --seed $s $OURS
      S=$(sched_of results/saner_sched_$bb.txt) && \
        unlearn runs/cloth/$bb/$sp/saner splits/$sp.json "$ckp" saner $S --seed $s
    done
  done
  $PY tools/summarize.py --runs runs/cloth --out results/cloth
  $PY tools/summarize.py --runs runs/cloth --out results/cloth_grouped --group
fi

if has cuhkd; then
  for bb in $BBS; do
    for lr in 1e-4 3e-5 1e-5; do
      grep -q '"step": 1200, "suite"' runs/dev_saner_cuhk/$bb/lr$lr/log.jsonl 2>/dev/null && continue
      unlearn runs/dev_saner_cuhk/$bb/lr$lr splits/cuhk_unseen_t50_s9.json "$(base_ckpt cuhk $bb)" saner \
        --steps 1200 --eval_every 100 --lr $lr --seed 0 --final_suite none
    done
    pick_sched runs/dev_saner_cuhk $bb 1e-4 3e-5 1e-5 2>> results/saner_cuhk_dev_log.txt \
      | tee results/saner_cuhk_sched_$bb.txt
  done
fi

if has cuhk; then
  for bb in $BBS; do
    S=$(sched_of results/saner_cuhk_sched_$bb.txt) || { echo "no cuhk saner schedule for $bb" >> runs/FAILED.txt; continue; }
    for s in $SEEDS; do
      unlearn runs/main/$bb/cuhk_unseen_t50_s$s/saner splits/cuhk_unseen_t50_s$s.json "$(base_ckpt cuhk $bb)" \
        saner $S --seed $s
    done
  done
fi

if has msmt; then
  for bb in $BBS; do
    S=$(sched_of results/saner_sched_$bb.txt) || continue
    for s in $SEEDS; do
      unlearn runs/main/$bb/msmt_unseen_t50_s$s/saner splits/msmt_unseen_t50_s$s.json "$(base_ckpt msmt $bb)" \
        saner $S --seed $s
    done
  done
fi

if has prccc; then
  for s in $SEEDS_X; do
    sp=prcc_unseen_t20_s$s
    for bb in $BBS; do
      for m in rcr dispersion tiu dereid; do
        unlearn runs/main/$bb/$sp/$m splits/$sp.json "$(base_ckpt prcc $bb)" $m $(sched prcc) $(lr_of $bb) --seed $s
      done
    done
  done
fi

$PY tools/summarize.py --runs runs/main --out results/main
$PY tools/summarize.py --runs runs/main --out results/main_grouped --group
