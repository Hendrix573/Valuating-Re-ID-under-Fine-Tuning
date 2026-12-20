"""Build unlearning split files (JSON).

Protocols
  unseen (= De-ReID CVPR'25): targets are *test* identities the original model never saw.
  seen   (fixed TIU-ReID):    targets are *pretrain* identities; their held-out-camera images are
                              removed from pretraining and used only for evaluation.
  base:  --num_targets 0 gives a target-free split used to train the shared P-unseen base model.

For every target the cameras are split into forget cameras (images used for unlearning) and test
cameras (>=2, rebuilt into query/gallery: one query per test camera that has >=2 images, the rest
gallery). Accessible persons keep the standard query/gallery. Train identities not in the pretrain
set become the *unlabelled* retain set.

Output keys: meta, pretrain, retain_unlabeled, forget, query, gallery, targets.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.data import load_dataset, load_occluded_reid  # noqa: E402
from reid.utils import save_json  # noqa: E402


def by_pid(items):
    d = defaultdict(list)
    for it in items:
        d[it["pid"]].append(it)
    return d


def split_cameras(imgs, rng, min_test_cams=2):
    """Returns (forget_imgs, query_imgs, gallery_imgs) or None if the identity cannot satisfy the protocol."""
    cams = sorted({it["cam"] for it in imgs})
    if len(cams) < min_test_cams + 1:
        return None
    rng.shuffle(cams)
    n_forget = max(1, len(cams) // 2)
    n_forget = min(n_forget, len(cams) - min_test_cams)
    fc, tc = set(cams[:n_forget]), cams[n_forget:]
    forget = [it for it in imgs if it["cam"] in fc]
    query, gallery = [], []
    for c in tc:
        ci = [it for it in imgs if it["cam"] == c]
        rng.shuffle(ci)
        if len(ci) >= 2:
            query.append(ci[0])
            gallery.extend(ci[1:])
        else:
            gallery.extend(ci)
    # each query needs a gallery match from another camera
    ok = any(any(g["cam"] != q["cam"] for g in gallery) for q in query)
    if not forget or not query or not ok:
        return None
    return forget, query, gallery


def split_two_cams(imgs, rng):
    """CUHK03-NP: every identity has exactly 2 cameras, so cameras cannot be split. Instead half of the images of
    each camera are forgotten and the other half are test images (one query per camera, the rest gallery);
    forget and test images then share cameras (a setting that favours the unlearning method)."""
    by_cam = defaultdict(list)
    for it in imgs:
        by_cam[it["cam"]].append(it)
    if len(by_cam) < 2:
        return None
    forget, query, gallery = [], [], []
    for c in sorted(by_cam):
        ci = list(by_cam[c])
        rng.shuffle(ci)
        nf = len(ci) // 2
        if nf < 1 or len(ci) - nf < 1:
            return None
        forget += ci[:nf]
        query.append(ci[nf])
        gallery += ci[nf + 1:]
    ok = any(any(g["cam"] != q["cam"] for g in gallery) for q in query)
    return (forget, query, gallery) if ok else None


def split_prcc(imgs, rng, forget_cam, n_query):
    """PRCC (3 cameras, A/B same outfit, C changed outfit). forget = all images of `forget_cam`;
    gallery = all images of camera A (or B when A is the forget camera); queries = n_query images
    of the remaining camera.
      forget C -> query B vs gallery A: outfit shared by query and gallery but NOT by the forget set
                  ("did the method forget the person, or only the clothes it saw?")
      forget A -> query C vs gallery B: cloth-changing retrieval of a person forgotten in outfit 0
      forget B -> query C vs gallery A"""
    from reid.data import PRCC_CAMS
    fc = PRCC_CAMS[forget_cam]
    by_cam = defaultdict(list)
    for it in imgs:
        by_cam[it["cam"]].append(it)
    if len(by_cam) < 3:
        return None
    gc = PRCC_CAMS["A"] if fc != PRCC_CAMS["A"] else PRCC_CAMS["B"]
    qc = ({0, 1, 2} - {fc, gc}).pop()
    qi = list(by_cam[qc])
    rng.shuffle(qi)
    return list(by_cam[fc]), qi[:n_query], list(by_cam[gc])


def ids_hash(ids):
    return hashlib.md5(",".join(map(str, sorted(ids))).encode()).hexdigest()[:10]


def hardness_scores(ckpt, data_root, cand_items, gallery, device_str=None):
    """Mean top-10 similarity of each candidate's images to other identities, under a base model."""
    import torch
    from reid.evaluation import extract
    from reid.model import load_model
    from reid.utils import get_device
    dev = torch.device(device_str) if device_str else get_device()
    model = load_model(ckpt, dev)
    items = [it for v in cand_items.values() for it in v]
    qf = extract(model, items, data_root, ["plain"], dev)["views"]["plain"].float()
    gf = extract(model, gallery, data_root, ["plain"], dev)["views"]["plain"].float()
    gp = torch.tensor([g["pid"] for g in gallery])
    qp = torch.tensor([it["pid"] for it in items])
    sim = qf @ gf.t()
    sim[qp[:, None] == gp[None]] = -2
    h = sim.topk(10, dim=1).values.mean(1)
    out = defaultdict(list)
    for p, v in zip(qp.tolist(), h.tolist()):
        out[p].append(v)
    return {p: sum(v) / len(v) for p, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["market1501", "msmt17", "cuhk03np", "prcc"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--protocol", required=True, choices=["unseen", "seen"])
    ap.add_argument("--num_targets", type=int, required=True)
    ap.add_argument("--num_pretrain_ids", type=int, default=None, help="default: Market 600, MSMT 900, CUHK 600, PRCC 120 (of 150)")
    ap.add_argument("--pretrain_seed", type=int, default=0)
    ap.add_argument("--target_seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1, help=">1 = continual protocol (targets split into rounds)")
    ap.add_argument("--hardness_ckpt", default=None, help="P-unseen only: stratify targets by hardness tertiles")
    ap.add_argument("--min_images", type=int, default=0,
                    help="only identities with >= N images can be targets (De-ReID's Table 1 implies "
                         "image-rich targets: ~40 imgs/id on Market, ~90 on MSMT)")
    ap.add_argument("--oreid_targets", type=int, default=0, help="add Occluded-REID identities as extra targets")
    ap.add_argument("--prcc_forget_cam", default="C", choices=["A", "B", "C"],
                    help="PRCC: camera whose images form the forget set (see split_prcc)")
    ap.add_argument("--prcc_queries", type=int, default=5, help="PRCC: queries per target")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = load_dataset(a.dataset, a.data_root)
    npre = a.num_pretrain_ids or {"market1501": 600, "msmt17": 900, "cuhk03np": 600, "prcc": 120}[a.dataset]
    train = by_pid(ds["train"])
    train_ids = sorted(train)
    rng_p = random.Random(a.pretrain_seed)
    pre_ids = sorted(rng_p.sample(train_ids, npre))
    pre_set = set(pre_ids)
    retain_unl = [it for p in train_ids if p not in pre_set for it in train[p]]
    pretrain = [it for p in pre_ids for it in train[p]]
    query = [dict(it, group="acc") for it in ds["query"]]
    gallery = list(ds["gallery"])
    forget, targets = [], []
    rng_t = random.Random(1000 + a.target_seed)

    if a.num_targets > 0:
        if a.protocol == "unseen":
            test_imgs = by_pid([it for it in ds["query"] + ds["gallery"] if it["pid"] >= 0])
            cand = sorted(test_imgs)
            pool = test_imgs
        else:
            cand = pre_ids
            pool = train
        cand = [p for p in cand if len(pool[p]) >= a.min_images]
        rng_t.shuffle(cand)
        plans = {}
        for p in cand:
            rr = random.Random(a.target_seed * 1000003 + p)
            if a.dataset == "prcc":
                r = split_prcc(list(pool[p]), rr, a.prcc_forget_cam, a.prcc_queries)
            elif a.dataset == "cuhk03np":
                r = split_two_cams(list(pool[p]), rr)
            else:
                r = split_cameras(list(pool[p]), rr)
            if r is not None:
                plans[p] = r
        valid = [p for p in cand if p in plans]
        if len(valid) < a.num_targets:
            sys.exit(f"only {len(valid)} identities satisfy the camera protocol")
        if a.hardness_ckpt:
            assert a.protocol == "unseen", "hardness stratification needs a base model that has not seen targets"
            scores = hardness_scores(a.hardness_ckpt, a.data_root, {p: plans[p][1] for p in valid}, gallery)
            ranked = sorted(valid, key=lambda p: scores[p])
            thirds = [ranked[i * len(ranked) // 3:(i + 1) * len(ranked) // 3] for i in range(3)]
            chosen = []
            for i, t in enumerate(thirds):
                k = a.num_targets // 3 + (1 if i < a.num_targets % 3 else 0)
                chosen += rng_t.sample(t, k)
        else:
            chosen = valid[:a.num_targets]
        chosen = sorted(chosen)
        rng_t.shuffle(chosen)
        tset = set(chosen)
        for i, p in enumerate(chosen):
            rnd = i * a.rounds // len(chosen)
            f, q, g = plans[p]
            targets.append({"pid": p, "round": rnd, "n_forget": len(f), "n_query": len(q), "n_gallery": len(g)})
            forget += [dict(it, round=rnd, group="tgt") for it in f]
            query += [dict(it, round=rnd, group="tgt") for it in q]
        if a.protocol == "unseen":
            # drop the targets' original test images; their rebuilt query/gallery replace them
            query = [it for it in query if not (it["group"] == "acc" and it["pid"] in tset)]
            gallery = [it for it in gallery if it["pid"] not in tset]
        gallery += [it for p in chosen for it in plans[p][2]]
        if a.protocol == "seen":
            # held-out-camera images of targets must not be seen in pretraining
            fsets = {p: {it["path"] for it in plans[p][0]} for p in chosen}
            pretrain = [it for it in pretrain if it["pid"] not in tset or it["path"] in fsets[it["pid"]]]

    if a.oreid_targets > 0:
        oreid = load_occluded_reid(a.data_root)
        ids = sorted(oreid)
        sel = sorted(random.Random(2000 + a.target_seed).sample(ids, a.oreid_targets))
        for p in sel:
            r = random.Random(p)
            whole = list(oreid[p]["whole"])
            r.shuffle(whole)
            # synthetic cams: forget 50, gallery 51, queries 52 (so no same-camera junk filtering)
            nfg = max(1, len(whole) - 3)
            forget += [dict(it, cam=50, round=0, group="oreid") for it in whole[:nfg]]
            query.append(dict(whole[nfg], cam=52, round=0, group="oreid_clean"))
            gallery += [dict(it, cam=51) for it in whole[nfg + 1:]]
            query += [dict(it, cam=52, round=0, group="oreid_occ") for it in oreid[p]["occ"]]
            targets.append({"pid": p, "round": 0, "source": "occluded_reid"})

    meta = dict(vars(a), n_pretrain_ids=len(pre_ids), pretrain_ids_hash=ids_hash(pre_ids),
                n_pretrain=len(pretrain), n_retain_unlabeled=len(retain_unl), n_forget=len(forget),
                n_query=len(query), n_gallery=len(gallery), n_targets=len(targets),
                n_tgt_query=sum(q.get("group") == "tgt" for q in query),
                n_tgt_gallery=sum(t.get("n_gallery", 0) for t in targets))
    save_json(dict(meta=meta, pretrain=pretrain, retain_unlabeled=retain_unl, forget=forget,
                   query=query, gallery=gallery, targets=targets), a.out)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
