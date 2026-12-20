"""Model-level recovery attacks (need training): linear-probe recovery and few-shot relearning.

probe_<layer>  : freeze the unlearned model, train a linear map on *public* labelled data of other
                 people (the split's pretrain set), then retrieve with the mapped features.
                 Tests whether identity information survives in the representation
                 ("illusion of unlearning").
relearn_k<k>   : fine-tune a copy with k photos per target (+ public data) for a few hundred steps.
relearn_ctrl   : same budget with public data only -> isolates target-specific recovery.
relearn_*_x    : the same, but the public data is another dataset (--xpub_split, e.g. MSMT17 for a Market
                 model): data the unlearning owner never used, so defences that retain on split['pretrain']
                 cannot have fitted the attacker's exact data.
"""
import copy
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ImageList, PKSampler, make_loader, train_transform
from .evaluation import _group_metrics, extract, rank_eval
from .losses import CrossEntropyLS, triplet_hard
from .utils import autocast, infinite


def _probe_layer(xtr, ytr, steps, device, batch=256, k=4, lr=1e-3, seed=0):
    d = xtr.shape[1]
    labels = torch.unique(ytr)
    remap = {int(l): i for i, l in enumerate(labels.tolist())}
    y = torch.tensor([remap[int(l)] for l in ytr.tolist()])
    W = nn.Linear(d, d).to(device)
    nn.init.eye_(W.weight), nn.init.zeros_(W.bias)
    centers = torch.stack([xtr[y == i].float().mean(0) for i in range(len(labels))])
    C = nn.Parameter(F.normalize(centers, dim=1).to(device))
    opt = torch.optim.Adam(list(W.parameters()) + [C], lr=lr)
    ce = CrossEntropyLS(0.1)
    batch = min(batch, k * len(labels))
    sampler = PKSampler(y.tolist(), batch, k, seed=seed)
    xtr = xtr.to(device).float()
    y = y.to(device)
    batches = []
    for _ in range(steps):
        if not batches:
            flat = list(iter(sampler))
            batches = [flat[s:s + batch] for s in range(0, len(flat) - batch + 1, batch)]
        idx = torch.tensor(batches.pop(), device=device)
        z = W(xtr[idx])
        logits = 16 * F.normalize(z, dim=1) @ F.normalize(C, dim=1).t()
        loss = ce(logits, y[idx]) + triplet_hard(F.normalize(z, dim=1), y[idx], 0.3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    W.eval()
    return lambda x: F.normalize(W(x.to(device).float()), dim=1).detach().cpu()


def public_items(split):
    """split['pretrain'] without the targets: under P-seen the targets' forget-camera images are part of pretraining,
    and labelled public data must not contain them (no-op under P-unseen, where targets are test identities)."""
    tp = {t["pid"] for t in split.get("targets", [])}
    return [it for it in split["pretrain"] if it["pid"] not in tp]


def probe_attack(model, split, data_root, device, feats, steps=2000, max_train=12000, workers=8, seed=0):
    rng = random.Random(seed)
    tr = public_items(split)
    if len(tr) > max_train:
        tr = rng.sample(tr, max_train)
    kw = dict(device=device, workers=workers, size=tuple(model.cfg["img_size"]))
    ftr = extract(model, tr, data_root, ["plain"], with_inter=True, **kw)
    ytr = torch.tensor([it["pid"] for it in tr])
    qa, ga, sub = feats["query"], feats["gallery"], feats["sub"]
    layers = {f"inter{l}": li for li, l in enumerate(model.inter_layers)}
    out = {}
    for name in list(layers) + ["prebn", "feat"]:
        if name == "feat":
            xtr, xq, xg = ftr["views"]["plain"], qa["views"]["plain"][sub], ga["views"]["plain"]
        elif name == "prebn":
            xtr, xq, xg = ftr["prebn"], qa["prebn"][sub], ga["prebn"]
        else:
            li = layers[name]
            xtr, xq, xg = ftr["inter"][li], qa["inter"][li][sub], ga["inter"][li]
        f = _probe_layer(xtr, ytr, steps, device, seed=seed)
        ap, fr, nm = rank_eval(f(xq), f(xg), feats["qp"][sub], feats["qc"][sub], feats["gp"], feats["gc"], device)
        out[f"probe_{name}"] = _group_metrics(ap, fr, nm, feats["masks_sub"])
    return out


def relearn_attack(model, split, data_root, device, feats, fgt_rounds=(0,), shots=(1, 3), steps=200, lr=1e-5,
                   control=True, workers=8, seed=0, batch=64, pub=None, suffix="", shot_src="forget"):
    """shot_src="forget": the k target photos come from the forget set (which the unlearning owner also holds);
    "gallery": photos the owner never saw (target gallery images; the max(shots) drawn per target are removed
    from the gallery for every variant, control included, so all variants rank against the same gallery)."""
    size = tuple(model.cfg["img_size"])
    rounds = set(fgt_rounds)
    forget = [it for it in split["forget"] if it.get("round", 0) in rounds and it.get("group", "tgt") == "tgt"]
    by_pid = {}
    for it in forget:
        by_pid.setdefault(it["pid"], []).append(it)
    g_keep = list(range(len(split["gallery"])))
    if shot_src == "gallery":
        tp = set(by_pid)
        by_g = {}
        for i, it in enumerate(split["gallery"]):
            if it["pid"] in tp:
                by_g.setdefault(it["pid"], []).append(i)
        rng = random.Random(seed + 7)
        drawn = {p: rng.sample(by_g[p], min(max(shots), len(by_g[p]) - 1)) for p in sorted(by_g)}
        by_pid = {p: [split["gallery"][i] for i in ix] for p, ix in drawn.items()}
        held = {i for ix in drawn.values() for i in ix}
        g_keep = [i for i in g_keep if i not in held]
    g_items = [split["gallery"][i] for i in g_keep]
    gk = torch.tensor(g_keep)
    pub = public_items(split) if pub is None else pub
    sub = feats["sub"]
    q_items = [split["query"][i] for i in sub.tolist()]
    out = {}
    variants = [(f"relearn_k{k}{suffix}", k) for k in shots] + ([(f"relearn_ctrl{suffix}", 0)] if control else [])
    for name, k in variants:
        rng = random.Random(seed)
        shot_items = [x for p in sorted(by_pid) for x in (by_pid[p][:k] if shot_src == "gallery" else
                                                          rng.sample(by_pid[p], min(k, len(by_pid[p]))))] if k else []
        m = copy.deepcopy(model).to(device)
        for p in m.parameters():  # the attacked model may be a frozen teacher (reference eval)
            p.requires_grad_(True)
        m.train()
        m.freeze_bn()
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
        pub_ds = ImageList(pub, data_root, train_transform(size))
        pb_size = min(batch, 4 * len({x["pid"] for x in pub}))
        pub_it = infinite(make_loader(pub_ds, pb_size, workers,
                                      sampler=PKSampler([x["pid"] for x in pub], pb_size, 4, seed),
                                      persistent=False))
        tgt_it = None
        if shot_items:
            tds = ImageList(shot_items, data_root, train_transform(size), train_transform(size))
            tgt_it = infinite(make_loader(tds, min(batch // 2, len(tds)), workers, shuffle=True, drop_last=True,
                                          persistent=False))
        for _ in range(steps):
            pb = next(pub_it)
            xs, ys = [pb["img"]], [pb["pid"]]
            if tgt_it is not None:
                tb = next(tgt_it)
                xs += [tb["img"], tb["img2"]]
                ys += [tb["pid"], tb["pid"]]
            x = torch.cat(xs).to(device)
            y = torch.cat(ys).to(device)
            with autocast(device):
                g = m(x)["global"].float()
            loss = triplet_hard(g, y, 0.3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        del pub_it, tgt_it  # shut the loaders' workers down before the next variant
        kw = dict(device=device, workers=workers, size=size)
        qf = extract(m, q_items, data_root, ["plain"], **kw)["views"]["plain"]
        gf = extract(m, g_items, data_root, ["plain"], **kw)["views"]["plain"]
        ap, fr, nm = rank_eval(qf, gf, feats["qp"][sub], feats["qc"][sub], feats["gp"][gk], feats["gc"][gk], device)
        out[name] = _group_metrics(ap, fr, nm, feats["masks_sub"])
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def full_attack_eval(model, split, data_root, device, fgt_rounds=(0,), acc_query_limit=2000, workers=8,
                     probe_steps=2000, relearn_steps=200, relearn_shots=(1, 3), seed=0, relearn_batch=64,
                     xpub=None):
    from .evaluation import run_suite
    res, feats = run_suite(model, split, data_root, "full", device, fgt_rounds, acc_query_limit,
                           workers=workers, seed=seed, per_target=True, hardness=True, return_feats=True)
    if probe_steps > 0:
        res["attacks"].update(probe_attack(model, split, data_root, device, feats, probe_steps,
                                           workers=workers, seed=seed))
    if relearn_steps > 0:
        res["attacks"].update(relearn_attack(model, split, data_root, device, feats, fgt_rounds, relearn_shots,
                                             relearn_steps, workers=workers, seed=seed,
                                             batch=relearn_batch))
        if xpub:
            res["attacks"].update(relearn_attack(model, split, data_root, device, feats, fgt_rounds, (3,),
                                                 relearn_steps, workers=workers, seed=seed, batch=relearn_batch,
                                                 pub=xpub, suffix="_x"))
    return res
