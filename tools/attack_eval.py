"""Standalone full attack evaluation of any checkpoint (e.g. re-evaluating old runs, or the original model).

python tools/attack_eval.py --split splits/market_unseen_t25_s0.json --ckpt runs/.../final.pt \
    --ref_ckpt runs/base/market_vit_p0/best.pt --out runs/.../attack_full.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.attacks import full_attack_eval  # noqa: E402
from reid.evaluation import summarize, trim_split  # noqa: E402
from reid.model import load_model  # noqa: E402
from reid.utils import get_device, load_json, save_json, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref_ckpt", default=None)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--fgt_rounds", default="0")
    ap.add_argument("--acc_query_limit", type=int, default=2000)
    ap.add_argument("--probe_steps", type=int, default=2000)
    ap.add_argument("--relearn_steps", type=int, default=200)
    ap.add_argument("--relearn_shots", default="1,3")
    ap.add_argument("--relearn_batch", type=int, default=64, help="public batch (target batch = half)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xpub_split", default="splits/msmt_base_p0.json")
    ap.add_argument("--debug_limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_seed(a.seed)
    dev = get_device()
    split = trim_split(load_json(a.split), a.debug_limit)
    rounds = [int(r) for r in a.fgt_rounds.split(",")]
    shots = tuple(int(s) for s in a.relearn_shots.split(","))

    def run(path):
        return full_attack_eval(load_model(path, dev), split, a.data_root, dev, rounds, a.acc_query_limit,
                                a.workers, a.probe_steps, a.relearn_steps, shots, a.seed, relearn_batch=a.relearn_batch,
                                xpub=load_json(a.xpub_split)["pretrain"] if a.xpub_split else None)

    res = run(a.ckpt)
    out = {"args": vars(a), "res": res}
    if a.ref_ckpt:
        out["ref"] = run(a.ref_ckpt)
        out["summary"] = summarize(res, out["ref"])
    save_json(out, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
