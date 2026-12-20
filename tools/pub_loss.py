"""Public-loss gap of unlearned checkpoints (forward only; tests Proposition 1 of the journal version).

  measure  for each --ckpts model: L_pub = batch-hard triplet loss (the benign attacker's objective, pre-BN feature)
           on fixed PK batches of labelled public data (split['pretrain'] without targets), and ||theta - theta_ref||_2.
           Writes {name: {L_pub, dL_pub, dist}} with dL_pub = L_pub(model) - L_pub(ref).
  random   norm-matched control: theta_ref + per-tensor Gaussian noise with the same Frobenius norm as
           (src - ref) in every tensor that src changes (same ||delta||, random direction).

python tools/pub_loss.py measure --split splits/market_official.json --ref runs/official/market/original.pt \
    --ckpts runs/official/market/unlearned.pt --out runs/official/market/pub_loss.json
python tools/pub_loss.py random --ref original.pt --src unlearned.pt --out random.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.attacks import public_items  # noqa: E402
from reid.data import ImageList, PKSampler, make_loader, test_transform  # noqa: E402
from reid.losses import triplet_hard  # noqa: E402
from reid.model import load_model, save_model  # noqa: E402
from reid.utils import autocast, get_device, load_json, save_json, set_seed  # noqa: E402


@torch.no_grad()
def pub_loss(model, batches, device):
    model.eval()
    tot = 0.0
    for x, y in batches:
        with autocast(device):
            g = model(x.to(device))["global"].float()
        tot += triplet_hard(g, y.to(device), 0.3).item()
    return tot / len(batches)


def dist(sd, ref):
    return sum((sd[k].float().cpu() - ref[k].float()).pow(2).sum().item() for k in ref if k in sd
               and ref[k].is_floating_point()) ** 0.5


def measure(a):
    set_seed(a.seed)
    dev = get_device()
    split = load_json(a.split)
    pub = public_items(split)
    # fixed PK batches (no augmentation), identical for every model
    loader = make_loader(ImageList(pub, a.data_root, test_transform((256, 128))), a.batch, a.workers,
                         sampler=PKSampler([x["pid"] for x in pub], a.batch, 4, a.seed), persistent=False)
    batches = []
    for b in loader:
        batches.append((b["img"], b["pid"]))
        if len(batches) == a.batches:
            break
    ref = load_model(a.ref, dev)
    ref_sd = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    l0 = pub_loss(ref, batches, dev)
    out = {"args": vars(a), "ref": {"L_pub": l0}, "models": {}}
    del ref
    for c in a.ckpts:
        m = load_model(c, dev)
        lc = pub_loss(m, batches, dev)
        out["models"][c] = {"L_pub": lc, "dL_pub": lc - l0, "dist": dist(m.state_dict(), ref_sd)}
        print(c, {k: round(v, 4) for k, v in out["models"][c].items()}, flush=True)
        del m
    save_json(out, a.out)


def random_like(a):
    torch.manual_seed(a.seed)
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)
    src = torch.load(a.src, map_location="cpu", weights_only=False)
    sd = {}
    for k, v in ref["state_dict"].items():
        d = src["state_dict"][k].float() - v.float()
        n = d.norm()
        if v.is_floating_point() and n > 0:
            r = torch.randn_like(d)
            v = (v.float() + r * (n / r.norm())).to(v.dtype)
        sd[k] = v
    m = load_model(a.ref)
    m.load_state_dict(sd)
    save_model(m, a.out, extra=dict(random_like=a.src, ref=a.ref, seed=a.seed))
    print("saved", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("measure")
    p.add_argument("--split", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--data_root", default="data")
    p.add_argument("--batches", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("random")
    p.add_argument("--ref", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"measure": measure, "random": random_like}[a.cmd](a)


if __name__ == "__main__":
    main()
