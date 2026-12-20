"""Unlearn the split's targets from a trained ReID model, validating with attacks throughout.

  step 0           : reference = original model (teacher) under the same suite (cached next to the ckpt)
  every eval_every : --eval_suite (default 'fast': plain/flip/gray/partial/erase/AQE/intermediate layers)
  end              : --final_suite (default 'full': + style TTA, re-ranking, linear probes, few-shot relearn)
Every evaluation logs R-1T/R-1O, H-mean, per-attack recovery and the worst case over attacks.
Continual protocol: --round r --init_ckpt <ckpt after round r-1>; targets of rounds <= r count as forgotten.
"""
import argparse
import os
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.attacks import full_attack_eval, public_items  # noqa: E402
from reid.data import ImageList, PKSampler, make_loader, strong_transform, train_transform  # noqa: E402
from reid.evaluation import extract, run_suite, summarize, trim_split  # noqa: E402
from reid.methods import METHODS, Unlearner  # noqa: E402
from reid.model import load_model, save_model  # noqa: E402
from reid.utils import (JsonlLogger, WallClock, file_tag, get_device, infinite, load_json,  # noqa: E402
                        save_json, set_seed)


def compact(res, summ):
    out = {}
    for a, g in res["attacks"].items():
        for grp in ("acc", "fgt", "pending", "oreid_clean", "oreid_occ", "acc_sc", "acc_cc"):
            m = g.get(grp, {})
            if m.get("n"):
                out[f"{a}/{grp}/R1"] = round(m["R1"], 2)
                out[f"{a}/{grp}/mAP"] = round(m["mAP"], 2)
    r = lambda v, n: None if v is None else round(v, n)  # noqa: E731
    for a, s in summ.items():
        out[f"{a}/H"] = r(s["H"], 2)
        out[f"{a}/rec"] = r(s["recovery"], 3)
        if a == "worst":
            out["worst/R1T"] = r(s["R1T"], 2)
            out["worst/Hu"] = r(s.get("H_util"), 2)
    return out


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--ckpt", required=True, help="original model (teacher / reference)")
    ap.add_argument("--init_ckpt", default=None, help="continual: start from the previous round's model")
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--eval_suite", default="fast", choices=["basic", "fast", "full"])
    ap.add_argument("--final_suite", default="full", choices=["none", "basic", "fast", "full"])
    ap.add_argument("--acc_query_limit", type=int, default=2000)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--lr", type=float, default=3e-5,
                    help="AdamW, full fine-tuning. De-ReID reports 3e-4, which collapses R1O within 50 steps "
                         "in our setting; 3e-5 chosen by the S1b sweep on the dev split")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--extra_lr_mult", type=float, default=10.0, help="lr multiplier for probes/discriminators")
    ap.add_argument("--batch_f", type=int, default=32)
    ap.add_argument("--k_f", type=int, default=4)
    ap.add_argument("--batch_r", type=int, default=48)
    ap.add_argument("--include_oreid", type=int, default=1)
    # objective hyper-parameters (defaults; see README for which ones are our assumptions)
    # retention used by EVERY method (S1b sweep, dev split): batch RCR x10 + anchor-bank RCR x10.
    # De-ReID's original is rcr_weight 1, rcr_bank 0, which does not keep R1O >= 75 in our setting.
    ap.add_argument("--rcr_weight", type=float, default=10.0)
    ap.add_argument("--rcr_bank", type=float, default=10.0,
                    help="weight of the anchor-bank relation term (0 = De-ReID's batch-only RCR)")
    ap.add_argument("--ga_bound", type=float, default=5.0)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--disp_weight", type=float, default=1.0)
    ap.add_argument("--tiu_ent", type=float, default=0.1)
    ap.add_argument("--tiu_adv", type=float, default=0.1)
    ap.add_argument("--gs_weight", type=float, default=1e-3)
    ap.add_argument("--sigma_c", type=float, default=1.0)
    ap.add_argument("--sigma_r", type=float, default=0.3)
    ap.add_argument("--trc_k", type=int, default=20)
    ap.add_argument("--lam1", type=float, default=1.0)
    ap.add_argument("--lam2", type=float, default=1.0)
    ap.add_argument("--lora_rank", type=int, default=0, help=">0: train LoRA only (any method)")
    ap.add_argument("--eot_views", type=int, default=3, help="ours: attack views per forget image (0 = off)")
    ap.add_argument("--rode_layers", default="feat,5,8", help="ours: layers with forgetting constraints")
    ap.add_argument("--probe_adv", type=float, default=0.1, help="ours: GRL weight of the probe adversary (0=off)")
    ap.add_argument("--fgt_weight", type=float, default=1.0,
                    help="ours: weight of the (layer-averaged) forgetting term; 1 = same scale as dispersion")
    ap.add_argument("--inter_ret", type=float, default=1.0,
                    help="ours: relation retention on the intermediate taps (x rcr_weight; 0 = off)")
    ap.add_argument("--tamper", type=float, default=1.0,
                    help="ours: weight of the anti-relearning term (forgetting loss at simulated fine-tuned weights; 0=off)")
    ap.add_argument("--tamper_steps", type=int, default=1, help="ours: inner sign-gradient steps of the simulated attacker")
    ap.add_argument("--tamper_lr", type=float, default=3e-4, help="ours: inner step size (per-weight, sign updates)")
    ap.add_argument("--tamper_every", type=int, default=1)
    ap.add_argument("--tamper_data", choices=["retain", "pretrain", "target"], default="retain",
                    help="retain = unlabelled accessible images (De-ReID protocol); pretrain = labelled public data "
                         "(assumes the owner kept its training labels; reported separately); target = simulate the "
                         "k-shot relearning attacker: labelled public data + the forget images (two views each)")
    ap.add_argument("--sup_ret", type=float, default=0.0,
                    help="any method: weight of a supervised retention term = the relearning attacker's own objective "
                         "(batch-hard triplet on labelled public data, split['pretrain']); keeps the unlearned model "
                         "near a minimum of that objective so benign fine-tuning has little to restore (0 = off)")
    ap.add_argument("--same_image_pairs", type=int, default=0, help="ours: also push apart views of one image")
    ap.add_argument("--wdist", type=float, default=0.0,
                    help="any method: Weight Dist Reg (Siddiqui et al. 2025, 'From Dormant to Deleted'): subtract "
                         "wdist * ||theta - theta_0||_2 so the unlearned model moves far from the original in weight "
                         "space, which they find resists retain-only relearning in classification (0 = off)")
    # final attacks
    ap.add_argument("--saner_quantile", type=float, default=0.6, help="saner: tau quantile (SANER's Market value)")
    ap.add_argument("--saner_k", type=int, default=0, help="saner: retain k-means clusters (0 = number of retain identities)")
    ap.add_argument("--probe_steps", type=int, default=2000)
    ap.add_argument("--relearn_steps", type=int, default=200)
    ap.add_argument("--relearn_shots", default="1,3")
    ap.add_argument("--relearn_batch", type=int, default=64, help="public batch (target batch = half)")
    ap.add_argument("--xpub_split", default="splits/msmt_base_p0.json",
                    help="relearn_*_x attacks fine-tune on this split's pretrain set (another dataset; '' = off)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=47.5)
    ap.add_argument("--debug_limit", type=int, default=0)
    return ap.parse_args(argv)


def reference(teacher, ckpt, split, a, suite, fgt_rounds, dev):
    """Original-model metrics under `suite`, cached beside the checkpoint (shared by all methods)."""
    tag = f"{os.path.splitext(os.path.basename(a.split))[0]}_{suite}_r{'-'.join(map(str, fgt_rounds))}" \
          f"_q{a.acc_query_limit}_d{a.debug_limit}_s{a.seed}_{file_tag(ckpt)}" + ("_x" if xpub_items(a) else "")
    path = os.path.join(os.path.dirname(os.path.abspath(ckpt)), f"ref_{tag}.json")
    if os.path.exists(path):
        return load_json(path)
    if suite == "full":
        res = full_attack_eval(teacher, split, a.data_root, dev, fgt_rounds, a.acc_query_limit, a.workers,
                               a.probe_steps, a.relearn_steps, tuple(int(s) for s in a.relearn_shots.split(",")),
                               a.seed, relearn_batch=a.relearn_batch, xpub=xpub_items(a))
    else:
        res = run_suite(teacher, split, a.data_root, suite, dev, fgt_rounds, a.acc_query_limit, workers=a.workers,
                        seed=a.seed, hardness=True)
    save_json(res, path)
    return res


@torch.no_grad()
def teacher_bank(teacher, forget, retain, data_root, dev, workers, n_anchor=4096, seed=0):
    import random
    ff = extract(teacher, forget, data_root, ["plain"], dev, workers=workers)["views"]["plain"].float()
    pids = torch.tensor([it["pid"] for it in forget])
    proto_pids = sorted(set(pids.tolist()))
    protos = torch.stack([ff[pids == p].mean(0) for p in proto_pids])
    sel = retain if len(retain) <= n_anchor else random.Random(seed).sample(retain, n_anchor)
    anchors = extract(teacher, sel, data_root, ["plain"], dev, workers=workers)["views"]["plain"].float()
    return protos, proto_pids, anchors


def xpub_items(a):
    return load_json(a.xpub_split)["pretrain"] if a.xpub_split and os.path.exists(a.xpub_split) else None


def target_relearn_batches(pub_it, tgt_it):
    while True:
        pb, tb = next(pub_it), next(tgt_it)
        yield {"img": torch.cat([pb["img"], tb["img"], tb["img2"]]), "pid": torch.cat([pb["pid"], tb["pid"], tb["pid"]])}


def tamper_step(un, params, fb, rb, t_it, a, step):
    """First-order anti-relearning: copy the weights, take `tamper_steps` sign steps along the attacker's
    relearning objective, compute the forgetting loss there, add its gradient (x tamper) to the current
    gradients and restore the weights. Must run after loss.backward() and before opt.step()."""
    saved = [p.detach().clone() for p in params]
    l_in = None
    for _ in range(a.tamper_steps):
        l_in = un.tamper_loss(next(t_it), a.tamper_data != "retain")
        gs = torch.autograd.grad(l_in, params, allow_unused=True)
        with torch.no_grad():
            for p, g in zip(params, gs):
                if g is not None:
                    p.sub_(a.tamper_lr * g.sign())
    l_f = un.forget_only(fb, rb, step)
    gs = torch.autograd.grad(l_f, params, allow_unused=True)
    with torch.no_grad():
        for p, p0, g in zip(params, saved, gs):
            p.copy_(p0)
            if g is not None:
                g = a.tamper * g.to(p.dtype)
                p.grad = g if p.grad is None else p.grad.add_(g)
    return {"tamper_inner": l_in.item(), "tamper_fgt": l_f.item()}


@torch.no_grad()
def saner_extras(model, split, a, fgt_rounds, dev):
    """Routing-based unlearning keeps the original weights: (1) white-box, force the R-branch or drop the
    adapters ('base' = the original model); (2) how often target / accessible images are routed to the
    F-branch under each test-time view (a query that escapes routing is retrieved by the R-branch)."""
    from reid.augment import apply_view
    from reid.data import ImageList, make_loader, test_transform
    from reid.evaluation import STYLE
    out = {}
    for mode in ("r", "base"):
        model.route_mode = mode
        r = run_suite(model, split, a.data_root, "basic", dev, fgt_rounds, a.acc_query_limit, workers=a.workers,
                      seed=a.seed)
        out[f"wb_{mode}"] = r["attacks"]["plain"]
    model.route_mode = "auto"
    model.eval()
    rounds = set(fgt_rounds)
    sets = {"q_tgt": [it for it in split["query"] if it.get("group") == "tgt" and it.get("round", 0) in rounds],
            "q_acc": [it for it in split["query"] if it.get("group", "acc") == "acc"][:2000]}
    tp = {it["pid"] for it in sets["q_tgt"]}
    sets["g_tgt"] = [it for it in split["gallery"] if it["pid"] in tp]
    views = sorted(set(STYLE) | {"upper", "lower", "erase"})
    size = tuple(model.cfg["img_size"])
    for name, items in sets.items():
        rates = {v: 0.0 for v in views}
        for bi, b in enumerate(make_loader(ImageList(items, a.data_root, test_transform(size)), 256, a.workers)):
            x = b["img"].to(dev)
            for v in views:
                rates[v] += model.route_of(apply_view(x, v, seed=bi)).sum().item()
        out[f"route_{name}"] = {v: round(100 * c / max(1, len(items)), 2) for v, c in rates.items()}
    out["tau"] = model.route_tau.item()
    return out


def main(argv=None):
    a = get_args(argv)
    set_seed(a.seed)
    dev = get_device()
    clock = WallClock(a.max_hours)
    os.makedirs(a.out, exist_ok=True)
    save_json(vars(a), os.path.join(a.out, "args.json"))
    log = JsonlLogger(os.path.join(a.out, "log.jsonl"))
    split = trim_split(load_json(a.split), a.debug_limit)
    fgt_rounds = list(range(a.round + 1))

    teacher = load_model(a.ckpt, dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    want = split["meta"]["pretrain_ids_hash"]
    have = getattr(teacher, "extra", {}).get("pretrain_ids_hash")
    if have and have != want:
        print(f"WARNING: ckpt was trained on pretrain ids {have}, split expects {want}")
    model = load_model(a.init_ckpt or a.ckpt, dev)
    model.train()
    model.freeze_bn()

    groups = {"tgt", "oreid"} if a.include_oreid else {"tgt"}
    forget = [it for it in split["forget"] if it.get("round", 0) == a.round and it.get("group", "tgt") in groups]
    retain = split["retain_unlabeled"]
    assert forget, "no forget images for this round"
    n_ids = len({it["pid"] for it in forget})
    protos, proto_pids, anchors = teacher_bank(teacher, forget, retain, a.data_root, dev, a.workers, seed=a.seed)

    if a.method == "saner" and not a.saner_k:  # SANER clusters the retain set into one prototype per identity
        a.saner_k = len({it["pid"] for it in retain if "pid" in it}) or 150
    un = Unlearner(a.method, model, teacher, a, protos, proto_pids, anchors, forget).to(dev)
    model.freeze_bn()
    p_model, p_extra = un.trainable()
    groups_opt = [{"params": p_model, "lr": a.lr}]
    if p_extra:
        groups_opt.append({"params": p_extra, "lr": a.lr * a.extra_lr_mult})
    opt = torch.optim.AdamW(groups_opt, weight_decay=a.wd) if a.opt == "adamw" else \
        torch.optim.SGD(groups_opt, momentum=0.9, weight_decay=a.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]

    bf = min(a.batch_f, a.k_f * n_ids)
    fds = ImageList(forget, a.data_root, train_transform(), strong_transform())
    f_it = infinite(make_loader(fds, bf, a.workers, sampler=PKSampler([it["pid"] for it in forget], bf, a.k_f, a.seed),
                                drop_last=True))
    rds = ImageList(retain, a.data_root, train_transform(), strong_transform())
    r_it = infinite(make_loader(rds, a.batch_r, a.workers, shuffle=True, drop_last=True))

    def pub_loader(seed_off):
        pub = public_items(split)
        tb = min(a.batch_r, 4 * len({x["pid"] for x in pub}))
        return infinite(make_loader(ImageList(pub, a.data_root, train_transform()), tb, a.workers,
                                    sampler=PKSampler([x["pid"] for x in pub], tb, 4, a.seed + seed_off)))

    s_it = pub_loader(2) if a.sup_ret > 0 else None
    w_pairs = [(p, tp) for (n, p), (tn, tp) in zip(model.named_parameters(), teacher.named_parameters())
               if p.requires_grad and n == tn and p.shape == tp.shape] if a.wdist > 0 else []
    t_it = None
    if a.method == "rode" and a.tamper > 0:
        if a.tamper_data == "pretrain":
            t_it = pub_loader(1)
        elif a.tamper_data == "target":  # same batch layout as attacks.relearn_attack (public + 2 views of targets)
            t_it = target_relearn_batches(pub_loader(1), infinite(make_loader(
                ImageList(forget, a.data_root, train_transform(), train_transform()), a.batch_r // 2, a.workers,
                shuffle=True, drop_last=True)))
        else:
            t_it = infinite(make_loader(ImageList(retain, a.data_root, train_transform(), train_transform()),
                                        a.batch_r, a.workers, shuffle=True, drop_last=True))

    ref_eval = reference(teacher, a.ckpt, split, a, a.eval_suite, fgt_rounds, dev)

    def evaluate(step):
        res = run_suite(model, split, a.data_root, a.eval_suite, dev, fgt_rounds, a.acc_query_limit,
                        workers=a.workers, seed=a.seed)
        summ = summarize(res, ref_eval)
        log.log({"step": step, "suite": a.eval_suite, "hours": round(clock.hours(), 3), **compact(res, summ)})
        return res, summ

    log.log({"step": 0, "reference": True, **compact(ref_eval, summarize(ref_eval, ref_eval))})
    if a.init_ckpt:
        evaluate(0)
    running = defaultdict(float)
    for step in range(1, a.steps + 1):
        scale = min(1.0, step / max(1, a.warmup))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * scale
        fb, rb = next(f_it), next(r_it)
        loss, logs = un(fb, rb, step)
        if s_it is not None:
            l_sup = un.tamper_loss(next(s_it), labelled=True)
            loss = loss + a.sup_ret * l_sup
            logs["sup"] = l_sup.item()
        if w_pairs:
            wd = torch.sqrt(sum(((p.float() - tp.float()) ** 2).sum() for p, tp in w_pairs) + 1e-12)
            loss = loss - a.wdist * wd
            logs["wdist"] = wd.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if t_it is not None and step % a.tamper_every == 0:
            logs.update(tamper_step(un, p_model, fb, rb, t_it, a, step))
        torch.nn.utils.clip_grad_norm_(p_model + p_extra, 5.0)
        opt.step()
        for k, v in logs.items():
            running[k] += v
        running["loss"] += loss.item()
        if step % 10 == 0:
            log.log({"step": step, **{k: round(v / 10, 5) for k, v in running.items()}}, echo=False)
            running.clear()
        if step % a.eval_every == 0 or step == a.steps or clock.expired():
            evaluate(step)
            save_model(model, os.path.join(a.out, "last.pt"), {"step": step, **getattr(teacher, "extra", {})})
        if clock.expired():
            print("wall-clock cap reached, stopping")
            break

    save_model(model, os.path.join(a.out, "final.pt"), {"step": step, **getattr(teacher, "extra", {})})
    del f_it, r_it, s_it, t_it  # release the training loaders' workers before the (long) final attack eval
    if a.final_suite != "none":
        final_model = load_model(os.path.join(a.out, "final.pt"), dev)
        shots = tuple(int(s) for s in a.relearn_shots.split(","))
        if a.final_suite == "full":
            res = full_attack_eval(final_model, split, a.data_root, dev, fgt_rounds, a.acc_query_limit, a.workers,
                                   a.probe_steps, a.relearn_steps, shots, a.seed, relearn_batch=a.relearn_batch,
                                   xpub=xpub_items(a))
        else:
            res = run_suite(final_model, split, a.data_root, a.final_suite, dev, fgt_rounds, a.acc_query_limit,
                            workers=a.workers, seed=a.seed, per_target=True)
        ref = reference(teacher, a.ckpt, split, a, a.final_suite, fgt_rounds, dev)
        summ = summarize(res, ref)
        out = {"args": vars(a), "res": res, "ref": ref, "summary": summ}
        if getattr(final_model, "switched", False):
            out["saner"] = saner_extras(final_model, split, a, fgt_rounds, dev)
        save_json(out, os.path.join(a.out, "final.json"))
        log.log({"final": a.final_suite, **compact(res, summ)})


if __name__ == "__main__":
    main()
