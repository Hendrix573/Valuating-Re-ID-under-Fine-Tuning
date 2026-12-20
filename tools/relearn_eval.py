"""Relearning attacks beyond the standard one in full_attack_eval (k-shot from the forget set, Adam 1e-5, 200 steps):
  *_h     the k target photos are ones the unlearning owner never saw (held-out target gallery images)
  *_lr4   10x learning rate (1e-4)
  *_s1000 5x more steps
Used to check that anti-relearning does not just fit the simulated attacker (S4e).
With --grid_lrs/--grid_steps it instead sweeps the attacker budget (cost-recovery curve): every lr x steps cell runs
k-shot relearning for --grid_shots plus the benign control (public data only); attacks are named relearn_k3_lr1e-05_s200.

python tools/relearn_eval.py --split splits/market_unseen_t50_s9.json --ckpt runs/.../final.pt --out runs/.../relearn_plus.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.attacks import relearn_attack  # noqa: E402
from reid.evaluation import run_suite  # noqa: E402
from reid.model import load_model  # noqa: E402
from reid.utils import get_device, load_json, save_json, set_seed  # noqa: E402

VARIANTS = {  # name -> (shot_src, lr, steps)
    "h": ("gallery", 1e-5, 200),
    "lr4": ("forget", 1e-4, 200),
    "s1000": ("forget", 1e-5, 1000),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--variants", default="h,lr4,s1000")
    ap.add_argument("--grid_lrs", default="", help="cost-recovery grid, e.g. 1e-5,1e-4 (overrides --variants)")
    ap.add_argument("--grid_steps", default="50,200,1000")
    ap.add_argument("--grid_shots", default="3")
    ap.add_argument("--acc_query_limit", type=int, default=2000)
    ap.add_argument("--relearn_batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps_scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_seed(a.seed)
    dev = get_device()
    split = load_json(a.split)
    model = load_model(a.ckpt, dev)
    res, feats = run_suite(model, split, a.data_root, "basic", dev, (0,), a.acc_query_limit, workers=a.workers,
                           seed=a.seed, return_feats=True)
    out = {"args": vars(a), "plain": res["attacks"]["plain"], "attacks": {}}
    if os.path.exists(a.out):  # resume an interrupted run (e.g. OOM on a shared GPU): keep finished cells
        out["attacks"] = load_json(a.out).get("attacks", {})
    if a.grid_lrs:
        shots = tuple(int(k) for k in a.grid_shots.split(","))
        for lr in [float(x) for x in a.grid_lrs.split(",")]:
            for st in [int(x) for x in a.grid_steps.split(",")]:
                suf = f"_lr{lr:.0e}_s{st}"
                if any(k.endswith(suf) for k in out["attacks"]):
                    continue
                r = relearn_attack(model, split, a.data_root, dev, feats, (0,), shots, max(1, int(st * a.steps_scale)),
                                   lr=lr, workers=a.workers, seed=a.seed, batch=a.relearn_batch, suffix=suf)
                out["attacks"].update(r)
                print(suf, {k: (round(x["acc"]["R1"], 2), round(x["fgt"]["R1"], 2)) for k, x in r.items()}, flush=True)
                save_json(out, a.out)
        out["complete"] = True
        save_json(out, a.out)
        print(f"saved {a.out}")
        return
    for v in a.variants.split(","):
        src, lr, steps = VARIANTS[v]
        steps = max(1, int(steps * a.steps_scale))
        if any(k.endswith(f"_{v}") for k in out["attacks"]):
            continue
        r = relearn_attack(model, split, a.data_root, dev, feats, (0,), (3,), steps, lr=lr, workers=a.workers,
                           seed=a.seed, batch=a.relearn_batch, suffix=f"_{v}", shot_src=src)
        out["attacks"].update(r)
        print(v, {k: round(x["fgt"]["R1"], 2) for k, x in r.items()}, flush=True)
        save_json(out, a.out)
    out["complete"] = True
    save_json(out, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
