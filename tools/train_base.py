"""Train the original ReID model on split['pretrain'] (CE + triplet, BNNeck), validating often.

Every --eval_every epochs the model is evaluated on the split's query/gallery with --eval_suite
(accessible R-1/mAP + the targets' R-1/mAP, i.e. the reference numbers before unlearning).
Logs: <out>/log.jsonl ; checkpoints: <out>/best.pt (best accessible mAP), <out>/last.pt.
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.data import ImageList, PKSampler, make_loader, train_transform  # noqa: E402
from reid.evaluation import run_suite, trim_split  # noqa: E402
from reid.losses import CrossEntropyLS, triplet_hard  # noqa: E402
from reid.model import ReIDNet, save_model  # noqa: E402
from reid.utils import (JsonlLogger, WallClock, autocast, get_device, load_json, save_json,  # noqa: E402
                        set_seed)

PRESETS = {
    # TransReID-style recipe for ImageNet ViT-B
    "vit_in21k": dict(opt="sgd", lr=0.008, wd=1e-4, epochs=120, warmup=5),
    # CLIP-ReID stage-2 style recipe for the CLIP image encoder
    "clip": dict(opt="adam", lr=5e-6, wd=1e-4, epochs=60, warmup=10),
}


def compact(res):
    out = {}
    for a, g in res["attacks"].items():
        for grp, m in g.items():
            if m.get("n"):
                out[f"{a}/{grp}/R1"] = round(m["R1"], 2)
                out[f"{a}/{grp}/mAP"] = round(m["mAP"], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--backbone", default="vit_in21k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--opt", choices=["sgd", "adam", "adamw"])
    ap.add_argument("--lr", type=float)
    ap.add_argument("--wd", type=float)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--eval_suite", default="basic", choices=["basic", "fast", "full"])
    ap.add_argument("--final_suite", default="fast", choices=["none", "basic", "fast", "full"])
    ap.add_argument("--acc_query_limit", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--max_hours", type=float, default=47.5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--debug_limit", type=int, default=0, help="smoke test: shrink eval/training sets")
    ap.add_argument("--max_iters", type=int, default=0, help="smoke test: iterations per epoch cap")
    a = ap.parse_args()
    for k, v in PRESETS.get(a.backbone, PRESETS["vit_in21k"]).items():
        if getattr(a, k) is None:
            setattr(a, k, v)

    set_seed(a.seed)
    dev = get_device()
    clock = WallClock(a.max_hours)
    os.makedirs(a.out, exist_ok=True)
    save_json(vars(a), os.path.join(a.out, "args.json"))
    log = JsonlLogger(os.path.join(a.out, "log.jsonl"))
    split = trim_split(load_json(a.split), a.debug_limit)
    all_rounds = sorted({t["round"] for t in split["targets"]}) or [0]

    pids = sorted({it["pid"] for it in split["pretrain"]})
    lmap = {p: i for i, p in enumerate(pids)}
    ds = ImageList(split["pretrain"], a.data_root, train_transform(), label_map=lmap)
    sampler = PKSampler([lmap[it["pid"]] for it in split["pretrain"]], a.batch, a.k, seed=a.seed)
    loader = make_loader(ds, a.batch, a.workers, sampler=sampler, drop_last=True)

    model = ReIDNet(a.backbone, len(pids), pretrained=bool(a.pretrained)).to(dev)
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    groups = [{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}]
    if a.opt == "sgd":
        opt = torch.optim.SGD(groups, lr=a.lr, momentum=0.9)
    elif a.opt == "adam":
        opt = torch.optim.Adam(groups, lr=a.lr)
    else:
        opt = torch.optim.AdamW(groups, lr=a.lr)
    ce, start, best = CrossEntropyLS(0.1), 0, -1.0
    state_path = os.path.join(a.out, "train_state.pt")
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"])
        start, best = st["epoch"], st["best"]
        print(f"resumed from epoch {start}")

    iters = len(loader) if not a.max_iters else min(a.max_iters, len(loader))
    total = a.epochs * iters
    meta = {"split": os.path.abspath(a.split), "pretrain_ids_hash": split["meta"]["pretrain_ids_hash"],
            "label_map": {str(k): v for k, v in lmap.items()}}

    def lr_at(it):
        w = a.warmup * iters
        if it < w:
            return a.lr * (0.1 + 0.9 * it / max(1, w))
        return a.lr * 0.5 * (1 + math.cos(math.pi * (it - w) / max(1, total - w)))

    def evaluate(epoch, suite):
        res = run_suite(model, split, a.data_root, suite, dev, fgt_rounds=all_rounds,
                        acc_query_limit=a.acc_query_limit, workers=a.workers, seed=a.seed)
        rec = {"epoch": epoch, "suite": suite, "hours": round(clock.hours(), 3), **compact(res)}
        log.log(rec)
        return res

    for epoch in range(start, a.epochs):
        model.train()
        tot, n = 0.0, 0
        for i, b in enumerate(loader):
            if i >= iters:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch * iters + i)
            x, y = b["img"].to(dev, non_blocking=True), b["pid"].to(dev)
            with autocast(dev):
                out = model(x, with_logits=True)
            loss = ce(out["logits"].float(), y) + triplet_hard(out["global"].float(), y, 0.3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item(), n + 1
        log.log({"epoch": epoch + 1, "loss": round(tot / max(n, 1), 4), "lr": opt.param_groups[0]["lr"],
                 "hours": round(clock.hours(), 3)})
        last = epoch + 1 == a.epochs or clock.expired()
        if (epoch + 1) % a.eval_every == 0 or last:
            res = evaluate(epoch + 1, a.eval_suite)
            score = res["attacks"]["plain"]["acc"]["mAP"]
            save_model(model, os.path.join(a.out, "last.pt"), dict(meta, epoch=epoch + 1))
            if score > best:
                best = score
                save_model(model, os.path.join(a.out, "best.pt"), dict(meta, epoch=epoch + 1, acc_mAP=score))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "best": best},
                   state_path)
        if clock.expired():
            print("wall-clock cap reached, stopping")
            break

    if a.final_suite != "none":
        from reid.model import load_model
        model = load_model(os.path.join(a.out, "best.pt"), dev)
        res = run_suite(model, split, a.data_root, a.final_suite, dev, fgt_rounds=all_rounds,
                        acc_query_limit=a.acc_query_limit, workers=a.workers, seed=a.seed, hardness=True)
        save_json(res, os.path.join(a.out, f"best_eval_{a.final_suite}.json"))
        log.log({"final": a.final_suite, **compact(res)})


if __name__ == "__main__":
    main()
