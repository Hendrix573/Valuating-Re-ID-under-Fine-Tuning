"""Weight-space diagnostics of unlearned checkpoints vs their original model (eval only, no training):
  dist      ||theta - theta_0||_2 and relative change per block (patch embed / each transformer block / head)
  interp    plain R1O / R1T along theta_0 + alpha (theta - theta_0), alpha in --alphas (linear mode connectivity:
            does forgetting appear only near alpha = 1, and is there a barrier on the way?)
Tests whether the explanation of 'From Dormant to Deleted' (Siddiqui et al. 2025: unlearned models that stay close to
the original are easily relearned) also holds for retrieval / unseen-identity forgetting.

python tools/weight_diag.py --runs runs/main/vit_in21k/market_unseen_t50_s0 --out results/weight_diag/vit_market.json
"""
import argparse
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.evaluation import run_suite  # noqa: E402
from reid.model import load_model  # noqa: E402
from reid.utils import get_device, load_json, save_json  # noqa: E402


def block_of(name):
    parts = name.split(".")
    if "blocks" in parts:
        i = parts.index("blocks")
        return f"block{int(parts[i + 1]):02d}"
    return parts[0] if len(parts) > 1 else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="dir holding <method>/final.pt + stdout args (one split)")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--acc_query_limit", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = get_device()
    out = load_json(a.out) if os.path.exists(a.out) else {}
    for fin in sorted(glob.glob(os.path.join(a.runs, "*", "final.json"))):
        rd = os.path.dirname(fin)
        name = os.path.basename(rd)
        stamp = os.path.getmtime(os.path.join(rd, "final.pt"))
        if name in out and out[name].get("stamp") == stamp:
            continue  # cached by name + checkpoint mtime (a run dir renamed by stale_wdr must not reuse its entry)
        args = load_json(fin).get("args") or {}
        split = load_json(args["split"])
        theta0 = {k: v.float() for k, v in load_model(args["ckpt"], "cpu").state_dict().items()}
        try:
            model = load_model(os.path.join(rd, "final.pt"), dev)
        except Exception as e:  # e.g. an unmerged LoRA checkpoint
            print(f"[skip] {name}: {e}", flush=True)
            continue
        theta1 = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        tot, blocks = 0.0, {}
        for k, v in theta1.items():
            if k not in theta0 or not v.is_floating_point() or "running" in k:
                continue
            d = (v - theta0[k]).pow(2).sum().item()
            b = blocks.setdefault(block_of(k), [0.0, 0.0])
            b[0] += d
            b[1] += theta0[k].pow(2).sum().item()
            tot += d
        rec = {"stamp": stamp, "l2": tot ** 0.5, "rel": {b: (d / max(n, 1e-12)) ** 0.5 for b, (d, n) in sorted(blocks.items())},
               "interp": {}}
        for al in [float(x) for x in a.alphas.split(",")]:
            mix = {k: (theta0[k] + al * (v - theta0[k])) if (k in theta0 and v.is_floating_point()) else v
                   for k, v in theta1.items()}
            model.load_state_dict({k: v.to(dev) for k, v in mix.items()})
            res = run_suite(model, split, a.data_root, "basic", dev, (0,), a.acc_query_limit, workers=a.workers)
            pl = res["attacks"]["plain"]
            rec["interp"][str(al)] = {"R1O": pl["acc"]["R1"], "R1T": pl["fgt"]["R1"]}
            print(name, al, rec["interp"][str(al)], flush=True)
        out[name] = rec
        print(name, "l2", round(rec["l2"], 3), flush=True)
        save_json(out, a.out)
        del model
        torch.cuda.empty_cache()
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
