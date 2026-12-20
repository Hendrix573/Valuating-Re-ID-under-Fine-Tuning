"""Unlearning objectives. Every method only sees
   forget batch : labelled images of the identities to forget (weak view `x`, strong view `x2`)
   retain batch : *unlabelled* images of accessible persons (weak `x`, strong `x2`)
plus a frozen teacher (the original model), as in the De-ReID protocol. Classification-style
baselines are adapted to retrieval with fixed cosine prototypes (target centroids) and a teacher
anchor bank of retain features; every baseline gets RCR for retention, as De-ReID did.

Methods: rcr (retention only), ga, scrub, boundary, labelaug, dispersion, tiu, gslora, dereid, rode (ours),
saner (SANER, CVPR'26: De-ReID losses on switchable F/R LoRA branches of a frozen model + test-time routing).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import RANDOM_POOL, apply_view
from .losses import CrossEntropyLS, dispersion, grad_reverse, rcr, rcr_bank, supcon, trc, triplet_hard
from .utils import autocast

METHODS = ("rcr", "ga", "scrub", "boundary", "labelaug", "dispersion", "tiu", "gslora", "dereid", "rode", "saner")


def _n(x):
    return F.normalize(x.float(), dim=1)


@torch.no_grad()
def saner_tau(f_protos, retain_feats, k, quantile, seed=0, iters=30):
    """SANER's routing threshold: k-means retain prototypes, then for every (forget or retain) prototype the
    highest cosine similarity to another prototype; tau = the given quantile of these maxima."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = min(k, len(retain_feats))
    c = retain_feats[torch.randperm(len(retain_feats), generator=g)[:k].to(retain_feats.device)].clone()
    for _ in range(iters):
        assign = (retain_feats @ c.t()).argmax(1)
        for j in range(k):
            sel = retain_feats[assign == j]
            if len(sel):
                c[j] = sel.mean(0)
        c = _n(c)
    allp = torch.cat([f_protos, c])
    sim = allp @ allp.t()
    sim.fill_diagonal_(-2)
    return sim.max(1)[0].quantile(quantile).item()


class Unlearner(nn.Module):
    def __init__(self, method, model, teacher, args, protos, proto_pids, anchors, forget_items):
        super().__init__()
        assert method in METHODS, method
        self.method = method
        self.model = model
        self.teacher = teacher
        self.a = args
        self.register_buffer("protos", _n(protos))
        self.pid2idx = {p: i for i, p in enumerate(proto_pids)}
        self.register_buffer("anchors", _n(anchors))
        self.lora_groups = None
        self.extra = nn.ModuleDict()
        dim = model.dim
        if method == "saner":
            model.add_switch(n_protos=len(protos))
            model.set_routing(protos, saner_tau(_n(protos), _n(anchors), args.saner_k,
                                                args.saner_quantile, args.seed))
        elif method == "gslora" or args.lora_rank > 0:
            self.lora_groups = model.add_lora(args.lora_rank if args.lora_rank > 0 else 8)
        if method == "labelaug":
            keys = sorted({(it["pid"], it["cam"]) for it in forget_items})
            self.pc2idx = {k: i for i, k in enumerate(keys)}
            self.extra["cls"] = nn.Linear(dim, len(keys), bias=False)
        if method == "tiu":
            self.extra["disc"] = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 1))
        if method == "rode" and args.probe_adv > 0:
            n_layers = len(self._rode_layers())
            self.extra["probes"] = nn.ModuleList([nn.Linear(dim, 256) for _ in range(n_layers)])
        self.ce = CrossEntropyLS(0.0)

    # ------------------------------------------------------------ helpers
    def trainable(self):
        ps = [p for p in self.model.parameters() if p.requires_grad]
        return ps, list(self.extra.parameters())

    def _local(self, pids):
        return torch.tensor([self.pid2idx[int(p)] for p in pids], device=self.protos.device)

    @torch.no_grad()
    def _teach(self, x):
        with autocast(x.device):
            return self.teacher(x)

    def _rode_layers(self):
        """'feat' (retrieval embedding) + intermediate CLS taps."""
        names = []
        for l in self.a.rode_layers.split(","):
            l = l.strip()
            if l == "feat":
                names.append("feat")
            elif l:
                assert int(l) in self.model.inter_layers, f"layer {l} not tapped by the model"
                names.append(int(l))
        return names

    def _layer(self, out, name):
        return out["feat"] if name == "feat" else out["inter"][self.model.inter_layers.index(name)]

    # ------------------------------------------------------------ main
    def forward(self, fb, rb, step):
        dev = self.protos.device
        a = self.a
        xf, xf2, pf = fb["img"].to(dev), fb["img2"].to(dev), fb["pid"].to(dev)
        xr, xr2 = rb["img"].to(dev), rb["img2"].to(dev)
        nf, nr = len(xf), len(xr)
        m = self.method
        logs = {}

        if m == "rode":
            return self._rode(xf, pf, xr, xr2, step)

        need_strong = m in ("dereid", "saner")
        x = torch.cat([xf, xr] + ([xf2, xr2] if need_strong else []))
        route = None
        if m == "saner":  # forget images train the F-branch, retain images the R-branch
            route = torch.cat([torch.ones(nf), torch.zeros(nr)] * 2).to(dev)
        with autocast(dev):
            out = self.model(x, route=route) if route is not None else self.model(x)
        feat = out["feat"].float()
        ff, fr = feat[:nf], feat[nf:nf + nr]
        tr = self._teach(xr)["feat"].float()
        L_ret = rcr(fr, tr)
        logs["rcr"] = L_ret.item()
        L_bank = rcr_bank(fr, tr, self.anchors) if a.rcr_bank > 0 else feat.sum() * 0

        if m == "rcr":
            L_f = feat.sum() * 0
        elif m in ("ga", "gslora"):
            logits = 30 * _n(ff) @ self.protos.t()
            ce = self.ce(logits, self._local(pf))
            L_f = -ce.clamp(max=a.ga_bound)
            if m == "gslora":
                gs = sum(torch.sqrt(sum((p ** 2).sum() for p in g) + 1e-12) for g in self.lora_groups)
                L_f = L_f + a.gs_weight * gs
        elif m == "scrub":
            tf = self._teach(xf)["feat"].float()
            t_f = F.softmax(_n(tf) @ self.anchors.t() / a.tau, 1)
            s_f = F.log_softmax(_n(ff) @ self.anchors.t() / a.tau, 1)
            t_r = F.softmax(_n(tr) @ self.anchors.t() / a.tau, 1)
            s_r = F.log_softmax(_n(fr) @ self.anchors.t() / a.tau, 1)
            kl_f = F.kl_div(s_f, t_f, reduction="batchmean")
            kl_r = F.kl_div(s_r, t_r, reduction="batchmean")
            L_f = kl_r - kl_f.clamp(max=a.ga_bound)
            logs["kl_f"] = kl_f.item()
        elif m == "boundary":
            tf = self._teach(xf)["feat"].float()
            nn_idx = (_n(tf) @ self.anchors.t()).argmax(1)  # nearest *other* identity (teacher view)
            L_f = (1 - (_n(ff) * self.anchors[nn_idx]).sum(1)).mean()
        elif m == "labelaug":
            y = torch.tensor([self.pc2idx[(int(p), int(c))] for p, c in zip(fb["pid"], fb["cam"])], device=dev)
            logits = 30 * _n(ff) @ _n(self.extra["cls"].weight).t()
            L_f = self.ce(logits, y) + triplet_hard(out["global"][:nf].float(), y, 0.3)
        elif m == "dispersion":
            L_f = a.disp_weight * dispersion(ff, pf)
        elif m == "tiu":
            logits = 30 * _n(ff) @ torch.cat([self.protos, self.anchors]).t()
            p = F.softmax(logits, 1)
            ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
            d_in = grad_reverse(torch.cat([ff, fr]), 1.0)
            d_y = torch.cat([torch.ones(nf), torch.zeros(nr)]).to(dev)
            bce = F.binary_cross_entropy_with_logits(self.extra["disc"](d_in).squeeze(1), d_y)
            c0 = _n(_n(fr).mean(0, keepdim=True))
            conf = (1 - (_n(ff) * c0).sum(1)).mean()
            zf = _n(ff)
            off = ~torch.eye(nf, dtype=torch.bool, device=dev)
            spr = (zf @ zf.t())[off].mean()
            L_f = -a.tiu_ent * ent + a.tiu_adv * bce + conf + spr
        elif m in ("dereid", "saner"):
            ff2, fr2 = feat[nf + nr:2 * nf + nr], feat[2 * nf + nr:]
            push = F.relu(a.sigma_c - (_n(ff) - _n(ff2)).pow(2).sum(1)).mean()
            pull = (_n(fr) - _n(fr2)).pow(2).sum(1).mean()
            L_f = a.lam1 * (push + pull) + a.lam2 * trc(ff, pf, fr, a.trc_k, a.sigma_r)
            logs.update(push=push.item(), pull=pull.item())
        else:
            raise ValueError(m)
        loss = L_f + a.rcr_weight * L_ret + a.rcr_bank * L_bank
        logs["L_f"] = L_f.item()
        return loss, logs

    # ------------------------------------------------------------ ours
    def forget_only(self, fb, rb, step):
        """RoDe forgetting term alone (no retention, no probe), evaluated at simulated fine-tuned weights."""
        dev = self.protos.device
        return self._rode(fb["img"].to(dev), fb["pid"].to(dev), rb["img"].to(dev), None, step, only_forget=True)

    def tamper_loss(self, b, labelled):
        """The relearning attacker's objective (batch-hard triplet on the global feature). Labelled public
        batch -> identity labels; unlabelled retain batch -> instance labels (two augmented views)."""
        dev = self.protos.device
        if labelled:
            x, y = b["img"].to(dev), b["pid"].to(dev)
        else:
            x = torch.cat([b["img"], b["img2"]]).to(dev)
            y = torch.arange(len(b["img"]), device=dev).repeat(2)
        with autocast(dev):
            g = self.model(x)["global"].float()
        return triplet_hard(g, y, 0.3)

    def _rode(self, xf, pf, xr, xr2, step, only_forget=False):
        """Attack-aware forgetting:
        (1) EOT: forgetting losses are applied to features of several attack views of each target image
            and to their TTA-average, so style-normalising / partial-body queries cannot undo them;
        (2) multi-layer: the same constraints on intermediate CLS taps (anti probe-recovery);
        (3) probe adversary: an online linear probe tries to re-identify targets from each layer,
            the backbone is trained against it through gradient reversal;
        (4) anti-relearning (tools/unlearn.py: tamper_step): the forgetting loss is also applied at weights
            moved a few steps along the relearning attacker's objective (first-order, like MAML/TAR).
        Retention: RCR + invariance pull on accessible persons (keeps their view-invariance)."""
        a = self.a
        dev = xf.device
        nf, nr = len(xf), len(xr)
        if a.eot_views > 0:
            pool = list(RANDOM_POOL)
            g = torch.Generator().manual_seed(step)
            picks = [pool[i] for i in torch.randperm(len(pool), generator=g)[:a.eot_views].tolist()]
            views = [xf] + [apply_view(xf, ("jit0" if v == "jit" else v), seed=step * 31 + k)
                            for k, v in enumerate(picks)]
        else:
            views = [xf]
        V = len(views)
        x = torch.cat(views + ([xr] if only_forget else [xr, xr2]))
        with autocast(dev):
            out = self.model(x)
        logs = {}
        L_f = x.new_zeros(())
        src = torch.arange(nf, device=dev).repeat(V)          # source image of each view feature
        pids_v = pf.repeat(V)
        same_img = src[:, None] == src[None]
        names = self._rode_layers()
        nL = len(names)  # forgetting terms are AVERAGED over layers (summing made RoDe ~6-9x stronger
        #                  than the dispersion baseline and collapsed R1O in S4)
        for li, name in enumerate(names):
            h = self._layer(out, name).float()
            hf = h[:V * nf]
            hr = h[V * nf:V * nf + nr]
            tta = _n(hf.view(V, nf, -1).mean(0))
            # pairs of *different* images of the same target, across all views
            l_disp = dispersion(hf, pids_v, exclude=None if a.same_image_pairs else same_img)
            l_disp_tta = dispersion(tta, pf)
            l_trc = trc(tta, pf, hr, a.trc_k, a.sigma_r)
            L_f = L_f + (0.5 * (l_disp + l_disp_tta) + a.lam2 * l_trc) / nL
            logs[f"disp_{name}"] = l_disp_tta.item()
            if "probes" in self.extra and not only_forget:
                z = self.extra["probes"][li](grad_reverse(torch.cat([hf[:nf], hr]), a.probe_adv))
                lbl = torch.cat([pf, -1 - torch.arange(nr, device=dev)])  # retain samples are negatives only
                anchor = torch.cat([torch.ones(nf, dtype=torch.bool), torch.zeros(nr, dtype=torch.bool)]).to(dev)
                l_probe = supcon(z, lbl, 0.1, anchor)
                L_f = L_f + l_probe / nL  # probe minimises; reversed gradient makes the backbone maximise
                logs[f"probe_{name}"] = l_probe.item()
        if only_forget:
            return a.fgt_weight * L_f
        t_out = self._teach(xr)
        tr = t_out["feat"].float()
        fr = out["feat"][V * nf:V * nf + nr].float()
        fr2 = out["feat"][V * nf + nr:].float()
        L_ret = rcr(fr, tr) * a.rcr_weight + a.lam1 * (_n(fr) - _n(fr2)).pow(2).sum(1).mean()
        if a.rcr_bank > 0:
            L_ret = L_ret + a.rcr_bank * rcr_bank(fr, tr, self.anchors)
        # intermediate layers that receive forgetting terms also get retention (relation consistency to
        # the teacher's taps on accessible persons); without it they had no constraint at all
        if a.inter_ret > 0:
            for name in names:
                if name != "feat":
                    hr_l = self._layer(out, name)[V * nf:V * nf + nr].float()
                    L_ret = L_ret + a.inter_ret * a.rcr_weight * rcr(hr_l, self._layer(t_out, name).float())
        logs.update(L_f=L_f.item(), rcr=L_ret.item())
        return a.fgt_weight * L_f + L_ret, logs
