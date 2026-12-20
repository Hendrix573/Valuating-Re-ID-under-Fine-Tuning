#!/usr/bin/env bash
# Stage 3e (2026-11-23): SANER (CVPR'26), the routing-based De-ReID SOTA: De-ReID losses on switchable F/R LoRA
# branches of a frozen model, test-time routing by similarity to the forgotten identities' prototypes.
#   dev    lr x steps per backbone on the Market dev split s9 (SANER's own lr 3e-4 + 1e-4, up to 1200 steps)
#   main   Market t50 s0/s1/s2, full attack suite + white-box (R-branch only / adapters off) + routing rates
#   cloth  PRCC forget-A (cloth-changing queries): does routing still catch targets in other clothes?
# PHASES selects a subset, e.g. PHASES="dev".
source "$(dirname "$0")/common.sh"
PHASES=${PHASES:-"dev main cloth"}
BBS=${BBS:-"vit_in21k clip"}
DEV_LRS=${DEV_LRS:-"3e-4 1e-4"}
has() { [[ " $PHASES " == *" $1 "* ]]; }

pick_sched() {  # pick_sched <bb> <lrs...>: R1O >= 90% of the original, then the lowest forget R1 (ties: higher R1O)
  $PY - "$@" <<'X'
import json, os, sys
bb, best = sys.argv[1], None
for lr in sys.argv[2:]:
    f = f"runs/dev_saner/{bb}/lr{lr}/log.jsonl"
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

if has dev; then
  for bb in $BBS; do
    for lr in $DEV_LRS; do
      grep -q '"step": 1200, "suite"' runs/dev_saner/$bb/lr$lr/log.jsonl 2>/dev/null && continue  # logs are enough
      unlearn runs/dev_saner/$bb/lr$lr splits/market_unseen_t50_s9.json "$(base_ckpt market $bb)" saner \
        --steps 1200 --eval_every 100 --lr $lr --seed 0 --final_suite none
    done
    pick_sched $bb $DEV_LRS 2>> results/saner_dev_log.txt | tee results/saner_sched_$bb.txt
  done
fi

sched_of() {  # "--lr X --steps N --eval_every M" from the dev pick
  set -- $(awk '{print $(NF-1), $NF}' results/saner_sched_$1.txt 2>/dev/null)
  [ $# = 2 ] && echo "--lr $1 --steps $2 --eval_every $(( $2 < 100 ? $2 : 100 ))"
}

if has main; then
  for bb in $BBS; do
    S=$(sched_of $bb) || { echo "no saner schedule for $bb" >> runs/FAILED.txt; continue; }
    for s in $SEEDS; do
      unlearn runs/main/$bb/market_unseen_t50_s$s/saner splits/market_unseen_t50_s$s.json "$(base_ckpt market $bb)" \
        saner $S --seed $s
    done
  done
  $PY tools/summarize.py --runs runs/main --out results/main
  $PY tools/summarize.py --runs runs/main --out results/main_grouped --group
fi

if has cloth; then
  for bb in $BBS; do
    S=$(sched_of $bb) || continue
    unlearn runs/cloth/$bb/prcc_unseen_fA_t20_s0/saner splits/prcc_unseen_fA_t20_s0.json "$(base_ckpt prcc $bb)" \
      saner $S --seed 0
  done
  $PY tools/summarize.py --runs runs/cloth --out results/cloth
fi
