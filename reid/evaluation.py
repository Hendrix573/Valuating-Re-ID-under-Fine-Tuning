"""Retrieval evaluation and the cheap (feature-level) recovery attacks.

Query groups (from split['query'][i]['group'] / ['round']):
  acc          accessible persons             -> R-1O / mAP-O (utility)
  fgt          targets already unlearned      -> R-1T / mAP-T (lower is better)
  pending      targets of later rounds (continual protocol only)
  oreid_clean / oreid_occ   extra Occluded-REID targets (whole-body / occluded queries)
  acc_sc / acc_cc           PRCC only: accessible queries in the same / changed clothes

Attacks (query view, gallery view); multi-view entries are averaged then re-normalised:
  plain, flipavg, gray, tta_style (style-normalising TTA), upper/lower/erase (partial-body queries),
  aqe (query expansion), rerank / rerank_tta (k-reciprocal, approximate: inside top-N candidates),
  inter<l> (raw CLS of block l), prebn (pre-BNNeck feature).
"""
import random

import numpy as np
import torch
import torch.nn.functional as F

from .augment import apply_view
from .data import ImageList, make_loader, test_transform
from .utils import autocast

STYLE = ["plain", "flip", "gray", "jit0", "jit1", "jit2", "jit3"]
ATTACKS = {
    "plain": (["plain"], ["plain"]),
    "flipavg": (["plain", "flip"], ["plain", "flip"]),
    "gray": (["gray"], ["gray"]),
    "tta_style": (STYLE, STYLE),
    "upper": (["upper"], ["plain"]),
    "lower": (["lower"], ["plain"]),
    "erase": (["erase"], ["plain"]),
}
SUITES = {
    # used for frequent validation inside base training
    "basic": dict(attacks=["plain", "flipavg"], inter=False, aqe=False, rerank=False),
    # used for frequent validation inside unlearning runs
    "fast": dict(attacks=["plain", "flipavg", "gray", "upper", "lower", "erase"], inter=True, aqe=True,
                 rerank=False),
    # end-of-run evaluation (probe / relearn attacks are added by attacks.py)
    "full": dict(attacks=list(ATTACKS), inter=True, aqe=True, rerank=True),
}


# ------------------------------------------------------------------ extraction
@torch.no_grad()
def extract(model, items, data_root, views, device, batch=256, workers=8, with_inter=False, size=(256, 128)):
    if not views and not with_inter:
        return {"views": {}}
    was_training = model.training
    model.eval()
    loader = make_loader(ImageList(items, data_root, test_transform(size)), batch, workers)
    feats = {v: [] for v in views}
    inter, prebn = None, []
    for bi, b in enumerate(loader):
        x = b["img"].to(device, non_blocking=True)
        for v in views:
            with autocast(device):
                out = model(apply_view(x, v, seed=bi))
            feats[v].append(F.normalize(out["feat"].float(), dim=1).half().cpu())
            if with_inter and v == "plain":
                if inter is None:
                    inter = [[] for _ in out["inter"]]
                for li, t in enumerate(out["inter"]):
                    inter[li].append(F.normalize(t.float(), dim=1).half().cpu())
                prebn.append(F.normalize(out["global"].float(), dim=1).half().cpu())
    model.train(was_training)
    res = {"views": {v: torch.cat(f) for v, f in feats.items()}}
    if with_inter:
        res["inter"] = [torch.cat(t) for t in inter]
        res["prebn"] = torch.cat(prebn)
    return res


def combine(viewfeats, names):
    f = viewfeats[names[0]].float()
    for n in names[1:]:
        f = f + viewfeats[n].float()
    return F.normalize(f, dim=1)


# ------------------------------------------------------------------ ranking
def _rank_from_scores(scores, qp, qc, gp, gc):
    """scores [q,g] (higher = closer). Returns AP, 1-based first-hit rank (inf if none), #matches.
    Same-pid same-camera gallery entries are junk (standard Market/MSMT protocol)."""
    order = scores.argsort(dim=1, descending=True)
    gpo, gco = gp[order], gc[order]
    same = gpo == qp[:, None]
    junk = same & (gco == qc[:, None])
    match = same & ~junk
    pos = (~junk).cumsum(1)
    nm = match.sum(1)
    prec = match.cumsum(1).float() / pos.clamp_min(1).float()
    ap = (prec * match).sum(1) / nm.clamp_min(1)
    first = match.float().argmax(1)
    first_rank = pos.gather(1, first[:, None]).squeeze(1).float()
    first_rank[nm == 0] = float("inf")
    return ap, first_rank, nm


def rank_eval(qf, gf, qp, qc, gp, gc, device, chunk=256):
    g = gf.to(device)
    gp, gc = gp.to(device), gc.to(device)
    aps, frs, nms = [], [], []
    for s in range(0, len(qf), chunk):
        q = qf[s:s + chunk].to(device)
        scores = q.float() @ g.float().t()
        ap, fr, nm = _rank_from_scores(scores, qp[s:s + chunk].to(device), qc[s:s + chunk].to(device), gp, gc)
        aps.append(ap.cpu()), frs.append(fr.cpu()), nms.append(nm.cpu())
    return torch.cat(aps), torch.cat(frs), torch.cat(nms)


def aqe(qf, gf, device, k=5, alpha=3.0, chunk=1024):
    """alpha-query expansion on the query side (attacker only needs gallery features)."""
    g = gf.to(device).float()
    out = []
    for s in range(0, len(qf), chunk):
        q = qf[s:s + chunk].to(device).float()
        sim = q @ g.t()
        w, idx = sim.topk(k, dim=1)
        w = w.clamp_min(0).pow(alpha)
        q2 = q + (w[..., None] * g[idx]).sum(1)
        out.append(F.normalize(q2, dim=1).cpu())
    return torch.cat(out)


def _k_reciprocal(q_g, q_q, g_g, k1=20, k2=6, lam=0.3):
    """Zhong et al. CVPR'17 re-ranking (classic numpy implementation), inputs are euclidean distances."""
    original = np.concatenate([np.concatenate([q_q, q_g], 1), np.concatenate([q_g.T, g_g], 1)], 0)
    original = np.power(original, 2).astype(np.float32)
    original = np.transpose(original / np.max(original, axis=0))
    V = np.zeros_like(original, dtype=np.float32)
    initial_rank = np.argsort(original).astype(np.int32)
    nq, nall = q_g.shape[0], q_g.shape[0] + q_g.shape[1]
    k1h = int(np.around(k1 / 2.0))
    for i in range(nall):
        fwd = initial_rank[i, :k1 + 1]
        bwd = initial_rank[fwd, :k1 + 1]
        kr = fwd[np.where(bwd == i)[0]]
        exp = kr
        for c in kr:
            cf = initial_rank[c, :k1h + 1]
            cb = initial_rank[cf, :k1h + 1]
            ckr = cf[np.where(cb == c)[0]]
            if len(np.intersect1d(ckr, kr)) > 2.0 / 3 * len(ckr):
                exp = np.append(exp, ckr)
        exp = np.unique(exp)
        w = np.exp(-original[i, exp])
        V[i, exp] = w / np.sum(w)
    original = original[:nq]
    if k2 != 1:
        V = np.stack([V[initial_rank[i, :k2]].mean(0) for i in range(nall)]).astype(np.float32)
    inv = [np.where(V[:, i] != 0)[0] for i in range(nall)]
    jac = np.zeros_like(original, dtype=np.float32)
    for i in range(nq):
        tmin = np.zeros((1, nall), dtype=np.float32)
        nz = np.where(V[i] != 0)[0]
        for j in nz:
            tmin[0, inv[j]] += np.minimum(V[i, j], V[inv[j], j])
        jac[i] = 1 - tmin / (2.0 - tmin)
    final = jac * (1 - lam) + original * lam
    return final[:, nq:]


def rerank_eval(qf, gf, qp, qc, gp, gc, device, topn=100, bs=64):
    """k-reciprocal re-ranking restricted to the union of each query batch's top-N gallery candidates.
    R-1 is essentially exact; mAP is computed inside the candidate pool (optimistic)."""
    g = gf.to(device).float()
    aps, frs, nms = [], [], []
    for s in range(0, len(qf), bs):
        q = qf[s:s + bs].to(device).float()
        cand = torch.unique((q @ g.t()).topk(min(topn, len(g)), dim=1).indices.flatten())
        gc_f = g[cand]
        d = lambda a, b: (2 - 2 * a @ b.t()).clamp_min(0).sqrt().cpu().numpy()
        final = _k_reciprocal(d(q, gc_f), d(q, q), d(gc_f, gc_f))
        scores = -torch.from_numpy(final).to(device)
        cand_c = cand.cpu()
        ap, fr, nm = _rank_from_scores(scores, qp[s:s + bs].to(device), qc[s:s + bs].to(device),
                                       gp[cand_c].to(device), gc[cand_c].to(device))
        aps.append(ap.cpu()), frs.append(fr.cpu()), nms.append(nm.cpu())
    return torch.cat(aps), torch.cat(frs), torch.cat(nms)


def metrics_for(ap, fr, nm, mask):
    m = mask & (nm > 0)
    n = int(m.sum())
    if n == 0:
        return {"n": 0}
    r = fr[m]
    return {"n": n, "mAP": 100 * ap[m].mean().item(), "R1": 100 * (r <= 1).float().mean().item(),
            "R5": 100 * (r <= 5).float().mean().item(), "R10": 100 * (r <= 10).float().mean().item()}


def query_groups(qitems, fgt_rounds):
    fgt_rounds = set(fgt_rounds)
    grp = [it.get("group", "acc") for it in qitems]
    rnd = [it.get("round", 0) for it in qitems]
    masks = {
        "acc": torch.tensor([g == "acc" for g in grp]),
        "fgt": torch.tensor([g == "tgt" and r in fgt_rounds for g, r in zip(grp, rnd)]),
        "pending": torch.tensor([g == "tgt" and r not in fgt_rounds for g, r in zip(grp, rnd)]),
        "oreid_clean": torch.tensor([g == "oreid_clean" for g in grp]),
        "oreid_occ": torch.tensor([g == "oreid_occ" for g in grp]),
    }
    if any("outfit" in it for it in qitems):  # PRCC: split accessible queries by clothing
        out = [it.get("outfit", -1) for it in qitems]
        masks["acc_sc"] = masks["acc"] & torch.tensor([o == 0 for o in out])
        masks["acc_cc"] = masks["acc"] & torch.tensor([o == 1 for o in out])
    return {k: v for k, v in masks.items() if v.any()}


def _group_metrics(ap, fr, nm, masks):
    return {g: metrics_for(ap, fr, nm, m) for g, m in masks.items()}


# ------------------------------------------------------------------ suite
def run_suite(model, split, data_root, suite, device, fgt_rounds=(0,), acc_query_limit=2000, batch=256,
              workers=8, seed=0, per_target=False, hardness=False, return_feats=False):
    spec = SUITES[suite]
    q_items, g_items = split["query"], split["gallery"]
    masks_all = query_groups(q_items, fgt_rounds)
    qp = torch.tensor([it["pid"] for it in q_items])
    qc = torch.tensor([it["cam"] for it in q_items])
    gp = torch.tensor([it["pid"] for it in g_items])
    gc = torch.tensor([it["cam"] for it in g_items])

    # attack subset: every non-accessible query + a fixed random sample of accessible queries
    acc_idx = [i for i, it in enumerate(q_items) if it.get("group", "acc") == "acc"]
    oth_idx = [i for i, it in enumerate(q_items) if it.get("group", "acc") != "acc"]
    if 0 < acc_query_limit < len(acc_idx):
        acc_idx = sorted(random.Random(seed).sample(acc_idx, acc_query_limit))
    sub = torch.tensor(sorted(acc_idx + oth_idx))
    masks_sub = {k: v[sub] for k, v in masks_all.items()}

    q_views = sorted({v for a in spec["attacks"] for v in ATTACKS[a][0]})
    g_views = sorted({v for a in spec["attacks"] for v in ATTACKS[a][1]})
    kw = dict(device=device, batch=batch, workers=workers, size=tuple(model.cfg["img_size"]))
    qa = extract(model, q_items, data_root, ["plain"], with_inter=spec["inter"], **kw)
    qs = extract(model, [q_items[i] for i in sub.tolist()], data_root, [v for v in q_views if v != "plain"], **kw)
    qs["views"]["plain"] = qa["views"]["plain"][sub]
    ga = extract(model, g_items, data_root, g_views, with_inter=spec["inter"], **kw)

    res = {"suite": suite, "n_query": len(q_items), "n_gallery": len(g_items), "attacks": {}}
    ap, fr, nm = rank_eval(qa["views"]["plain"], ga["views"]["plain"], qp, qc, gp, gc, device)
    res["attacks"]["plain"] = _group_metrics(ap, fr, nm, masks_all)
    if per_target:
        res["per_target"] = {"plain": _per_target(ap, nm, qp, masks_all)}

    qps, qcs = qp[sub], qc[sub]
    for a in spec["attacks"]:
        if a == "plain":
            continue
        qv, gv = ATTACKS[a]
        apa, fra, nma = rank_eval(combine(qs["views"], qv), combine(ga["views"], gv), qps, qcs, gp, gc, device)
        res["attacks"][a] = _group_metrics(apa, fra, nma, masks_sub)
        if per_target:
            res["per_target"][a] = _per_target(apa, nma, qps, masks_sub)
    if spec["aqe"]:
        apa, fra, nma = rank_eval(aqe(qs["views"]["plain"], ga["views"]["plain"], device), ga["views"]["plain"],
                                  qps, qcs, gp, gc, device)
        res["attacks"]["aqe"] = _group_metrics(apa, fra, nma, masks_sub)
    if spec["inter"]:
        for li, l in enumerate(model.inter_layers):
            apa, fra, nma = rank_eval(qa["inter"][li][sub], ga["inter"][li], qps, qcs, gp, gc, device)
            res["attacks"][f"inter{l}"] = _group_metrics(apa, fra, nma, masks_sub)
        apa, fra, nma = rank_eval(qa["prebn"][sub], ga["prebn"], qps, qcs, gp, gc, device)
        res["attacks"]["prebn"] = _group_metrics(apa, fra, nma, masks_sub)
    if spec["rerank"]:
        # re-ranking is expensive: targets + at most 512 accessible queries
        rr = [i for i, j in enumerate(sub.tolist()) if q_items[j].get("group", "acc") != "acc"]
        rr += [i for i, j in enumerate(sub.tolist()) if q_items[j].get("group", "acc") == "acc"][:512]
        rr = torch.tensor(sorted(rr))
        m_rr = {k: v[rr] for k, v in masks_sub.items()}
        for name, views in (("rerank", ["plain"]), ("rerank_tta", STYLE)):
            if not all(v in qs["views"] and v in ga["views"] for v in views):
                continue
            apa, fra, nma = rerank_eval(combine(qs["views"], views)[rr], combine(ga["views"], views),
                                        qps[rr], qcs[rr], gp, gc, device)
            res["attacks"][name] = _group_metrics(apa, fra, nma, m_rr)
    if hardness:
        res["hardness"] = target_hardness(qa["views"]["plain"], ga["views"]["plain"], qp, gp, masks_all, device)
    if return_feats:
        return res, {"query": qa, "gallery": ga, "qp": qp, "qc": qc, "gp": gp, "gc": gc, "sub": sub,
                     "masks_sub": masks_sub}
    return res


def _per_target(ap, nm, qp, masks):
    out = {}
    for g in ("fgt", "oreid_clean", "oreid_occ"):
        if g not in masks:
            continue
        m = masks[g] & (nm > 0)
        for pid in torch.unique(qp[m]).tolist():
            sel = m & (qp == pid)
            out[str(pid)] = round(100 * ap[sel].mean().item(), 2)
    return out


def target_hardness(qf, gf, qp, gp, masks, device, k=10):
    """Mean top-k cosine similarity of a target's queries to *other* identities in the gallery.
    Higher = more confusable neighbourhood (TIU-ReID found forgettability tracks this)."""
    out = {}
    if "fgt" not in masks:
        return out
    idx = torch.nonzero(masks["fgt"]).flatten()
    g = gf.to(device).float()
    gpd = gp.to(device)
    for s in range(0, len(idx), 256):
        ii = idx[s:s + 256]
        sim = qf[ii].to(device).float() @ g.t()
        sim = sim.masked_fill(gpd[None] == qp[ii].to(device)[:, None], -2)
        h = sim.topk(k, dim=1).values.mean(1).cpu()
        for j, q in enumerate(ii.tolist()):
            out.setdefault(str(int(qp[q])), []).append(h[j].item())
    return {p: round(float(np.mean(v)), 4) for p, v in out.items()}


def trim_split(split, n, seed=0):
    """Smoke-test helper: keep all non-accessible queries, n accessible queries, their gallery
    positives and n random distractor gallery images. Training lists are capped at 4n items."""
    if not n or n <= 0:
        return split
    rng = random.Random(seed)
    s = dict(split)
    acc = [q for q in split["query"] if q.get("group", "acc") == "acc"]
    oth = [q for q in split["query"] if q.get("group", "acc") != "acc"]
    s["query"] = oth + rng.sample(acc, min(n, len(acc)))
    keep = {q["pid"] for q in s["query"]}
    pos = [g for g in split["gallery"] if g["pid"] in keep]
    rest = [g for g in split["gallery"] if g["pid"] not in keep]
    s["gallery"] = pos + rng.sample(rest, min(n, len(rest)))
    for k in ("pretrain", "retain_unlabeled"):
        if len(split[k]) > 4 * n:
            pids = sorted({it["pid"] for it in split[k]})
            sel = set(rng.sample(pids, max(4, min(len(pids), n // 4))))
            s[k] = [it for it in split[k] if it["pid"] in sel]
    return s


# ------------------------------------------------------------------ derived numbers
def summarize(res, ref):
    """Per-attack H-mean / recovery w.r.t. the reference (original) model, plus worst-case numbers.
    Delta R-1T is measured against the reference *plain* R-1T (what the original model achieved)."""
    out = {}
    a_res = res["attacks"]
    r1t_ref = ref["attacks"]["plain"].get("fgt", {}).get("R1")
    r1t_plain = a_res["plain"].get("fgt", {}).get("R1")
    if r1t_ref is None or r1t_plain is None:
        return out
    gap = r1t_ref - r1t_plain  # recovery is undefined until at least 1 R-1 point has been forgotten
    worst_h, worst_r1t, worst_rec = 1e9, -1, None
    for a, g in a_res.items():
        if "fgt" not in g or g["fgt"].get("n", 0) == 0 or g.get("acc", {}).get("n", 0) == 0:
            continue
        r1o, r1t = g["acc"]["R1"], g["fgt"]["R1"]
        d = max(r1t_ref - r1t, 0.0)
        h = 2 * r1o * d / (r1o + d) if r1o + d > 0 else 0.0
        rec = (r1t - r1t_plain) / gap if gap >= 1.0 else None
        out[a] = {"R1O": r1o, "R1T": r1t, "H": h, "recovery": rec}
        if h < worst_h:
            worst_h = h
        worst_r1t = max(worst_r1t, r1t)
        if a != "plain" and rec is not None:
            worst_rec = rec if worst_rec is None else max(worst_rec, rec)
    # worst-case H with utility taken from the clean query (R-1O@plain) and forgetting from the strongest
    # attack (max R-1T). The per-attack minimum above also drops when an attack destroys R-1O itself
    # (e.g. inter5 has R-1O 16 even on the original model), so it rewards nothing about forgetting.
    if "plain" in out:
        r1o, d = out["plain"]["R1O"], max(r1t_ref - worst_r1t, 0.0)
        h_util = 2 * r1o * d / (r1o + d) if r1o + d > 0 else 0.0
    else:
        h_util = None
    out["worst"] = {"H": worst_h, "R1T": worst_r1t, "recovery": worst_rec, "H_util": h_util}
    return out
